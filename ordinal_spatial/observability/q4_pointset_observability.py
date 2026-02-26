"""
Layer-OBS: 点集级 Q4 可观测上界提取（独立实现）。

设计目的
--------
1. 与 `q4_observability.py` 解耦：本模块独立定义配置、数据结构与流程。
2. 从“每物体一个中心点”扩展到“每物体多个几何点”。
3. 统一输出点级四元关系：`d(p_i,p_j) ? d(p_k,p_l)`，`? ∈ {<, >, unknown}`。

说明
----
- 单视角：基于选定视角的 2D 点距离比较。
- 多视角：使用多视角 2D 距离包络 `[min, max]` 进行保守判定。
- 本模块不依赖深度网络或分割网络，仅使用 metadata 中的几何字段。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import heapq
import json
import math

import numpy as np


@dataclass
class PointSetOBSConfig:
    """
    点集级 Layer-OBS 配置。

    参数:
        mode:
            - single_view: 单视角 2D 点距离
            - multi_view: 多视角 2D 距离区间包络
        single_view_id:
            单视角模式下优先使用的 view_id
        point_template:
            - sparse: 中心 + 轴向关键点（默认，更稳健）
            - dense: 更密的形状点集（约束更多）
        include_center:
            点集中是否包含中心点
        epsilon:
            Q4 判定阈值
        normalize_2d:
            是否将像素距离除以图像对角线
        cross_object_point_pairs:
            若为 True，仅保留“跨物体”的点对距离（不含同物体点对）
        disjoint_pairs_only:
            Q4 的两组点对是否必须不共享点
        disjoint_object_quads:
            Q4 的两组点对涉及的物体集合是否必须互不重叠
        drop_unknown:
            是否在最终输出中过滤 unknown
        max_points_total:
            全场景点数上限（防止组合爆炸）；超过时按稳定顺序截断
        max_constraints_output:
            最多保留多少条 Q4 约束到输出（0 表示不截断）。
            注意: 即使截断输出，仍会做全量组合计算并给出全量统计。
        image_width/image_height/default_fov_deg:
            简化投影参数
        align_to_metadata_centers:
            是否将投影点对齐到 metadata 的中心点像素。
            注意：若 metadata 与图像存在漂移，开启该项会导致可视化错位。
        use_metadata_landmarks:
            是否优先使用 metadata 中导出的真实几何 landmarks。
        metadata_landmarks_visibility_only:
            使用 metadata landmarks 时，是否仅保留 visible=True 的点。
    """

    mode: str = "single_view"
    single_view_id: str = "view_0"

    point_template: str = "sparse"
    include_center: bool = True

    epsilon: float = 0.05
    normalize_2d: bool = True

    cross_object_point_pairs: bool = False
    disjoint_pairs_only: bool = True
    disjoint_object_quads: bool = False
    drop_unknown: bool = False

    max_points_total: int = 120
    max_constraints_output: int = 0

    image_width: int = 480
    image_height: int = 320
    default_fov_deg: float = 50.0
    align_to_metadata_centers: bool = False
    use_metadata_landmarks: bool = True
    metadata_landmarks_visibility_only: bool = True

    def validate(self):
        """配置合法性检查。"""
        if self.mode not in {"single_view", "multi_view"}:
            raise ValueError(f"Invalid mode: {self.mode}")
        if self.point_template not in {"sparse", "dense"}:
            raise ValueError(f"Invalid point_template: {self.point_template}")
        if self.epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")
        if not (0 < self.default_fov_deg < 179):
            raise ValueError("default_fov_deg must be in (0, 179)")
        if self.max_points_total <= 0:
            raise ValueError("max_points_total must be positive")
        if self.max_constraints_output < 0:
            raise ValueError("max_constraints_output must be non-negative")


@dataclass
class ScenePoint:
    """场景中的一个可比较点。"""

    id: str
    object_id: str
    shape: str
    size: str
    tag: str
    coords_3d: Tuple[float, float, float]
    views: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "object_id": self.object_id,
            "shape": self.shape,
            "size": self.size,
            "tag": self.tag,
            "coords_3d": list(self.coords_3d),
            "views": self.views,
        }


@dataclass
class PointPairInterval:
    """点对距离区间证据。"""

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
            "support_views": self.support_views,
            "note": self.note,
        }


@dataclass
class PointSetQ4Constraint:
    """点级四元关系判定结果。"""

    pair1: Tuple[str, str]
    pair2: Tuple[str, str]
    comparator: str
    delta_min: float
    delta_max: float
    dist1: PointPairInterval
    dist2: PointPairInterval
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
            "support_views": self.support_views,
            "reason": self.reason,
        }


@dataclass
class PointSetObservabilityReport:
    """点集级 Layer-OBS 报告。"""

    scene_id: str
    mode: str
    assumptions: Dict[str, Any]
    point_index: List[Dict[str, Any]]
    constraints: List[PointSetQ4Constraint]
    stats: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "mode": self.mode,
            "assumptions": self.assumptions,
            "point_index": self.point_index,
            "stats": self.stats,
            "q4": [c.to_dict() for c in self.constraints],
        }

    def save(self, path: str):
        """保存 JSON。"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


class PointSetOBSQ4Extractor:
    """
    点集级 Layer-OBS Q4 提取器。

    核心流程：
    1. 为每个物体生成多点（sparse/dense）
    2. 将点投影到选定视角，构建可比较的点索引
    3. 生成点对距离区间
    4. 构建并判定 Q4 约束
    """

    def __init__(self, config: Optional[PointSetOBSConfig] = None):
        self.config = config or PointSetOBSConfig()
        self.config.validate()
        self._last_build_stats: Dict[str, int] = {}

    def extract(self, scene_meta: Dict[str, Any]) -> PointSetObservabilityReport:
        """执行场景级点集 Q4 可观测提取。"""
        scene_id = scene_meta.get("scene_id", "unknown")
        objects = self._build_object_map(scene_meta.get("objects", []))
        views = self._select_views(scene_meta.get("views", []))

        points = self._build_scene_points(objects, views)
        pair_intervals = self._compute_pair_intervals(points, views)
        constraints, q4_stats = self._build_q4_constraints(pair_intervals, points)
        n_total = int(q4_stats["n_q4_total"])
        n_decidable = int(q4_stats["n_q4_decidable"])
        n_unknown = int(q4_stats["n_q4_unknown"])
        n_output = int(len(constraints))
        stats = {
            "n_objects": len(objects),
            "n_points": len(points),
            "n_point_pairs": len(pair_intervals),
            "n_q4_total": n_total,
            "n_q4_decidable": n_decidable,
            "n_q4_unknown": n_unknown,
            "n_q4_output": n_output,
            "output_ratio": (n_output / n_total) if n_total > 0 else 0.0,
            "decidable_ratio": (n_decidable / n_total) if n_total > 0 else 0.0,
        }

        assumptions = {
            "layer": "OBS",
            "representation": "pointset",
            "mode": self.config.mode,
            "point_template": self.config.point_template,
            "distance_model": "2d_point_distance",
            "normalize_2d": self.config.normalize_2d,
            "cross_object_point_pairs": self.config.cross_object_point_pairs,
            "disjoint_pairs_only": self.config.disjoint_pairs_only,
            "disjoint_object_quads": self.config.disjoint_object_quads,
            "align_to_metadata_centers": self.config.align_to_metadata_centers,
            "use_metadata_landmarks": self.config.use_metadata_landmarks,
            "metadata_landmarks_visibility_only": self.config.metadata_landmarks_visibility_only,
            "landmark_usage": dict(self._last_build_stats),
            "epsilon": self.config.epsilon,
            "drop_unknown": self.config.drop_unknown,
            "max_constraints_output": self.config.max_constraints_output,
        }

        return PointSetObservabilityReport(
            scene_id=scene_id,
            mode=self.config.mode,
            assumptions=assumptions,
            point_index=[p.to_dict() for p in points],
            constraints=constraints,
            stats=stats,
        )

    def _build_object_map(self, objects: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """构建对象字典。"""
        out: Dict[str, Dict[str, Any]] = {}
        for obj in objects:
            oid = obj.get("id")
            if not oid:
                continue
            coords = obj.get("3d_coords", obj.get("position_3d", [0.0, 0.0, 0.0]))
            if not isinstance(coords, list) or len(coords) < 3:
                coords = [0.0, 0.0, 0.0]
            landmarks_3d: List[Dict[str, Any]] = []
            for lm in obj.get("landmarks_3d", []):
                if not isinstance(lm, dict):
                    continue
                tag = str(lm.get("tag", ""))
                c3 = lm.get("coords_3d")
                if not tag or (not isinstance(c3, list)) or len(c3) < 3:
                    continue
                landmarks_3d.append(
                    {
                        "tag": tag,
                        "coords_3d": [float(c3[0]), float(c3[1]), float(c3[2])],
                    }
                )
            out[oid] = {
                "id": oid,
                "shape": str(obj.get("shape", "unknown")),
                "size": str(obj.get("size", "medium")).lower(),
                "rotation": float(obj.get("rotation", 0.0)),
                "coords_3d": [float(coords[0]), float(coords[1]), float(coords[2])],
                "landmarks_3d": landmarks_3d,
            }
        return out

    def _build_view_landmark_lookup(
        self,
        views: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
        """
        构建 view->object->tag 的 2D landmark 查找表。

        兼容字段:
        - landmarks_2d
        - landmarks
        """
        out: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        for view in views:
            vid = str(view.get("view_id", "view"))
            obj_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for vo in view.get("objects", []):
                oid = str(vo.get("id", ""))
                if not oid:
                    continue
                lm_map: Dict[str, Dict[str, Any]] = {}
                lms = vo.get("landmarks_2d", vo.get("landmarks", []))
                if isinstance(lms, list):
                    for lm in lms:
                        if not isinstance(lm, dict):
                            continue
                        tag = str(lm.get("tag", ""))
                        pc = lm.get("pixel_coords")
                        if (not tag) or (not isinstance(pc, list)) or len(pc) < 2:
                            continue
                        lm_map[tag] = {
                            "u": float(pc[0]),
                            "v": float(pc[1]),
                            "z": float(pc[2] if len(pc) > 2 else 0.0),
                            "visible": bool(lm.get("visible", True)),
                        }
                obj_map[oid] = lm_map
            out[vid] = obj_map
        return out

    def _select_views(self, views: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """按模式选择视角。"""
        if not views:
            return []
        if self.config.mode == "multi_view":
            return views
        for view in views:
            if view.get("view_id") == self.config.single_view_id:
                return [view]
        return [views[0]]

    def _build_scene_points(
        self,
        objects: Dict[str, Dict[str, Any]],
        views: List[Dict[str, Any]],
    ) -> List[ScenePoint]:
        """为每个对象生成多点并附加各视角投影。"""
        points: List[ScenePoint] = []
        view_lm_lookup = self._build_view_landmark_lookup(views)
        n_obj_total = 0
        n_obj_meta_landmarks = 0
        n_obj_template_fallback = 0
        for oid in sorted(objects.keys()):
            n_obj_total += 1
            obj = objects[oid]
            world_points: List[Tuple[str, np.ndarray]] = []
            meta_landmarks = obj.get("landmarks_3d", [])
            if self.config.use_metadata_landmarks and isinstance(meta_landmarks, list) and meta_landmarks:
                n_obj_meta_landmarks += 1
                for lm in sorted(meta_landmarks, key=lambda x: str(x.get("tag", ""))):
                    tag = str(lm.get("tag", ""))
                    if (not self.config.include_center) and tag == "center":
                        continue
                    c3 = lm.get("coords_3d")
                    if (not tag) or (not isinstance(c3, list)) or len(c3) < 3:
                        continue
                    world_points.append((tag, np.array([float(c3[0]), float(c3[1]), float(c3[2])], dtype=float)))

            # 回退: 若 metadata 不含 landmarks，则使用模板点
            if not world_points:
                n_obj_template_fallback += 1
                local_points = self._sample_local_points(
                    shape=obj["shape"],
                    size_label=obj["size"],
                    template=self.config.point_template,
                    include_center=self.config.include_center,
                )
                world_points = self._local_to_world(
                    center=np.array(obj["coords_3d"], dtype=float),
                    rotation_deg=float(obj["rotation"]),
                    local_points=local_points,
                )

            for idx, (tag, p3) in enumerate(world_points):
                pid = f"{oid}::{idx:02d}:{tag}"
                sp = ScenePoint(
                    id=pid,
                    object_id=oid,
                    shape=obj["shape"],
                    size=obj["size"],
                    tag=tag,
                    coords_3d=(float(p3[0]), float(p3[1]), float(p3[2])),
                    views={},
                )
                points.append(sp)

        # 控制组合规模，稳定截断
        if len(points) > self.config.max_points_total:
            points = points[: self.config.max_points_total]

        # 按视角投影并对齐到 metadata 中心点像素
        for view in views:
            vid = view.get("view_id", "view")
            center_offsets: Dict[str, Tuple[float, float]] = {}
            if self.config.align_to_metadata_centers:
                center_offsets = self._compute_center_alignment_offset(view, points)
            for p in points:
                used_meta_2d = False
                lm_meta = (
                    view_lm_lookup.get(vid, {})
                    .get(p.object_id, {})
                    .get(p.tag)
                )
                if isinstance(lm_meta, dict):
                    if self.config.metadata_landmarks_visibility_only and (not bool(lm_meta.get("visible", True))):
                        continue
                    u = float(lm_meta.get("u", 0.0))
                    v = float(lm_meta.get("v", 0.0))
                    z = float(lm_meta.get("z", 0.0))
                    used_meta_2d = True
                else:
                    uvz = self._project_point_to_view(np.array(p.coords_3d, dtype=float), view)
                    if uvz is None:
                        continue
                    u, v, z = uvz
                if not used_meta_2d:
                    off = center_offsets.get(p.object_id)
                    if off is not None:
                        u += off[0]
                        v += off[1]
                if not self._inside_image(u, v):
                    continue
                p.views[vid] = [float(u), float(v), float(z)]

        self._last_build_stats = {
            "n_objects_total": int(n_obj_total),
            "n_objects_with_metadata_landmarks": int(n_obj_meta_landmarks),
            "n_objects_template_fallback": int(n_obj_template_fallback),
        }
        return points

    def _compute_center_alignment_offset(
        self,
        view: Dict[str, Any],
        points: List[ScenePoint],
    ) -> Dict[str, Tuple[float, float]]:
        """
        计算“投影中心 -> metadata 中心像素”的对齐偏移。

        目的:
        - 缓解简化相机模型与真实渲染参数不完全一致导致的系统误差。
        """
        offsets: Dict[str, Tuple[float, float]] = {}

        observed: Dict[str, np.ndarray] = {}
        for vo in view.get("objects", []):
            oid = vo.get("id")
            pc = vo.get("pixel_coords", vo.get("position_2d"))
            if oid and isinstance(pc, list) and len(pc) >= 2:
                observed[oid] = np.array([float(pc[0]), float(pc[1])], dtype=float)

        for p in points:
            if p.tag != "center":
                continue
            uvz = self._project_point_to_view(np.array(p.coords_3d, dtype=float), view)
            if uvz is None:
                continue
            if p.object_id not in observed:
                continue
            proj = np.array([float(uvz[0]), float(uvz[1])], dtype=float)
            delta = observed[p.object_id] - proj
            offsets[p.object_id] = (float(delta[0]), float(delta[1]))

        return offsets

    def _compute_pair_intervals(
        self,
        points: List[ScenePoint],
        views: List[Dict[str, Any]],
    ) -> Dict[Tuple[str, str], PointPairInterval]:
        """生成所有点对距离区间。"""
        by_id = {p.id: p for p in points}
        point_ids = sorted(by_id.keys())
        intervals: Dict[Tuple[str, str], PointPairInterval] = {}

        for a, b in combinations(point_ids, 2):
            pa = by_id[a]
            pb = by_id[b]
            if self.config.cross_object_point_pairs and pa.object_id == pb.object_id:
                continue
            inter = self._pair_interval(pa, pb, views)
            intervals[(a, b)] = inter
        return intervals

    def _pair_interval(
        self,
        pa: ScenePoint,
        pb: ScenePoint,
        views: List[Dict[str, Any]],
    ) -> PointPairInterval:
        """单个点对的距离区间。"""
        vals: List[Tuple[str, float]] = []
        for view in views:
            vid = view.get("view_id", "view")
            ua = pa.views.get(vid)
            ub = pb.views.get(vid)
            if ua is None or ub is None:
                continue
            d = self._distance_2d(np.array(ua[:2], dtype=float), np.array(ub[:2], dtype=float))
            if self.config.normalize_2d:
                d = d / self._image_diagonal()
            vals.append((vid, float(d)))

        if not vals:
            return PointPairInterval(
                pair=(pa.id, pb.id),
                lower=0.0,
                upper=float("inf"),
                support_views=[],
                note="no_common_visible_view",
            )

        if self.config.mode == "single_view":
            vid, d = vals[0]
            return PointPairInterval(
                pair=(pa.id, pb.id),
                lower=d,
                upper=d,
                support_views=[vid],
                note="single_view_2d_distance",
            )

        ds = [x[1] for x in vals]
        return PointPairInterval(
            pair=(pa.id, pb.id),
            lower=min(ds),
            upper=max(ds),
            support_views=[x[0] for x in vals],
            note="multi_view_2d_envelope",
        )

    def _build_q4_constraints(
        self,
        pair_intervals: Dict[Tuple[str, str], PointPairInterval],
        points: List[ScenePoint],
    ) -> Tuple[List[PointSetQ4Constraint], Dict[str, int]]:
        """
        由点对区间构建 Q4 判定。

        返回:
        - 约束列表（可能按 max_constraints_output 截断）
        - 全量统计（不受截断影响）
        """
        point_to_obj = {p.id: p.object_id for p in points}
        pairs = sorted(pair_intervals.keys())
        out: List[PointSetQ4Constraint] = []
        n_total = 0
        n_decidable = 0
        n_unknown = 0
        cap = int(self.config.max_constraints_output)
        use_cap = cap > 0
        # heap 元素: (decidable_flag, margin_score, stable_idx, constraint)
        keep_heap: List[Tuple[int, float, int, PointSetQ4Constraint]] = []
        stable_idx = 0

        for p1, p2 in combinations(pairs, 2):
            if self.config.disjoint_pairs_only and (set(p1) & set(p2)):
                continue
            if self.config.disjoint_object_quads:
                objs1 = {point_to_obj[p1[0]], point_to_obj[p1[1]]}
                objs2 = {point_to_obj[p2[0]], point_to_obj[p2[1]]}
                if objs1 & objs2:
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

            n_total += 1
            if comp in {"<", ">"}:
                n_decidable += 1
            else:
                n_unknown += 1

            if self.config.drop_unknown and comp == "unknown":
                continue

            cst = PointSetQ4Constraint(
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
            if not use_cap:
                out.append(cst)
                continue

            stable_idx += 1
            flag, margin = self._constraint_score(cst)
            item = (flag, margin, stable_idx, cst)
            if len(keep_heap) < cap:
                heapq.heappush(keep_heap, item)
            else:
                if (flag, margin, stable_idx) > (keep_heap[0][0], keep_heap[0][1], keep_heap[0][2]):
                    heapq.heapreplace(keep_heap, item)

        if use_cap:
            out = [x[3] for x in sorted(keep_heap, key=lambda t: (t[0], t[1], t[2]), reverse=True)]

        return out, {
            "n_q4_total": int(n_total),
            "n_q4_decidable": int(n_decidable),
            "n_q4_unknown": int(n_unknown),
        }

    @staticmethod
    def _constraint_score(cst: PointSetQ4Constraint) -> Tuple[int, float]:
        """
        约束保留打分:
        - 可判定优先（flag=1）
        - margin 越大越稳健
        """
        comp = cst.comparator
        if comp == "<":
            return 1, float(-cst.delta_max)
        if comp == ">":
            return 1, float(cst.delta_min)
        return 0, 0.0

    # ---------- Point templates ----------
    def _sample_local_points(
        self,
        shape: str,
        size_label: str,
        template: str,
        include_center: bool,
    ) -> List[Tuple[str, np.ndarray]]:
        """按形状与模板生成局部点。"""
        s = self._size_to_scale(size_label)
        shape = str(shape).lower()

        pts: List[Tuple[str, np.ndarray]] = []
        if include_center:
            pts.append(("center", np.array([0.0, 0.0, 0.0], dtype=float)))

        if template == "sparse":
            # 稀疏模板: 4 个侧向关键点 + 1 个顶部点
            base = [
                ("x_plus", np.array([+s, 0.0, 0.0], dtype=float)),
                ("x_minus", np.array([-s, 0.0, 0.0], dtype=float)),
                ("y_plus", np.array([0.0, +s, 0.0], dtype=float)),
                ("y_minus", np.array([0.0, -s, 0.0], dtype=float)),
                ("z_plus", np.array([0.0, 0.0, +s], dtype=float)),
            ]
            pts.extend(base)
            return pts

        # dense 模板
        if shape == "cube":
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        tag = f"v_{int(sx)}_{int(sy)}_{int(sz)}"
                        pts.append((tag, np.array([sx * s, sy * s, sz * s], dtype=float)))
            return pts

        if shape == "sphere":
            pts.extend(
                [
                    ("x_plus", np.array([+s, 0.0, 0.0], dtype=float)),
                    ("x_minus", np.array([-s, 0.0, 0.0], dtype=float)),
                    ("y_plus", np.array([0.0, +s, 0.0], dtype=float)),
                    ("y_minus", np.array([0.0, -s, 0.0], dtype=float)),
                    ("z_plus", np.array([0.0, 0.0, +s], dtype=float)),
                    ("z_minus", np.array([0.0, 0.0, -s], dtype=float)),
                ]
            )
            return pts

        # cylinder / unknown: 圆周 8 点 + 上下中心
        r = 0.8 * s
        for i in range(8):
            ang = 2.0 * math.pi * i / 8.0
            pts.append(
                (
                    f"rim_{i}",
                    np.array([r * math.cos(ang), r * math.sin(ang), 0.0], dtype=float),
                )
            )
        pts.extend(
            [
                ("top_center", np.array([0.0, 0.0, +s], dtype=float)),
                ("bottom_center", np.array([0.0, 0.0, -s], dtype=float)),
            ]
        )
        return pts

    def _local_to_world(
        self,
        center: np.ndarray,
        rotation_deg: float,
        local_points: List[Tuple[str, np.ndarray]],
    ) -> List[Tuple[str, np.ndarray]]:
        """局部点旋转平移到世界坐标。仅考虑绕 Z 轴旋转。"""
        theta = math.radians(rotation_deg)
        c, s = math.cos(theta), math.sin(theta)
        rz = np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        out: List[Tuple[str, np.ndarray]] = []
        for tag, p in local_points:
            pw = center + rz @ p
            out.append((tag, pw))
        return out

    # ---------- Camera / projection ----------
    def _project_point_to_view(
        self,
        point_w: np.ndarray,
        view: Dict[str, Any],
    ) -> Optional[Tuple[float, float, float]]:
        """将 3D 点投影到像素坐标，返回 (u, v, depth_cam)。"""
        cam = view.get("camera", {})
        pos = np.array(cam.get("position", [0.0, 0.0, 10.0]), dtype=float)
        look_at = np.array(cam.get("look_at", [0.0, 0.0, 0.0]), dtype=float)
        up = np.array([0.0, 0.0, 1.0], dtype=float)

        forward = look_at - pos
        fn = np.linalg.norm(forward)
        if fn < 1e-12:
            return None
        forward /= fn

        right = np.cross(forward, up)
        rn = np.linalg.norm(right)
        if rn < 1e-12:
            return None
        right /= rn

        true_up = np.cross(right, forward)
        un = np.linalg.norm(true_up)
        if un < 1e-12:
            return None
        true_up /= un

        fx, fy, cx, cy = self._intrinsics_from_fov(
            self.config.image_width,
            self.config.image_height,
            float(cam.get("fov", self.config.default_fov_deg)),
        )

        v = point_w - pos
        x_cam = float(np.dot(v, right))
        y_cam = float(np.dot(v, true_up))
        z_cam = float(np.dot(v, forward))
        if z_cam <= 1e-9:
            return None

        u = fx * (x_cam / z_cam) + cx
        pix_v = cy - fy * (y_cam / z_cam)
        return float(u), float(pix_v), float(z_cam)

    # ---------- Small utils ----------
    @staticmethod
    def _size_to_scale(size_label: str) -> float:
        """
        CLEVR 风格尺寸近似映射。

        - small: 0.35
        - large: 0.70
        - medium/unknown: 0.50
        """
        s = str(size_label).lower()
        if s == "small":
            return 0.35
        if s == "large":
            return 0.70
        return 0.50

    @staticmethod
    def _distance_2d(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _image_diagonal(self) -> float:
        return float(math.hypot(self.config.image_width, self.config.image_height))

    def _inside_image(self, u: float, v: float) -> bool:
        return (0.0 <= u < self.config.image_width) and (0.0 <= v < self.config.image_height)

    @staticmethod
    def _intrinsics_from_fov(
        width: int,
        height: int,
        fov_deg: float,
    ) -> Tuple[float, float, float, float]:
        """简化 pinhole 内参。"""
        f = (height / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        return f, f, width / 2.0, height / 2.0


def extract_layer_obs_q4_pointset(
    scene_meta: Dict[str, Any],
    config: Optional[PointSetOBSConfig] = None,
) -> PointSetObservabilityReport:
    """点集级 Q4 提取便捷接口。"""
    return PointSetOBSQ4Extractor(config).extract(scene_meta)


def load_scene_meta(path: str) -> Dict[str, Any]:
    """加载 metadata JSON。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_on_file(
    metadata_path: str,
    output_path: Optional[str] = None,
    config: Optional[PointSetOBSConfig] = None,
) -> PointSetObservabilityReport:
    """单文件执行并可选保存。"""
    scene = load_scene_meta(metadata_path)
    report = extract_layer_obs_q4_pointset(scene, config=config)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        report.save(output_path)
    return report
