"""
Layer-OBS 可观测上界判定模块。

本子包实现了面向 Q4（四元距离比较）的可观测上界提取：
- 输入: 场景 metadata（相机位姿、像素坐标、物体尺寸）
- 输出: `<` / `>` / `unknown` 的结构化 Q4 约束
"""

from .q4_observability import (
    LayerOBSConfig,
    Q4ObservabilityConstraint,
    ObservabilityReport,
    LayerOBSQ4Extractor,
    extract_layer_obs_q4,
)
from .q4_pointset_observability import (
    PointSetOBSConfig,
    ScenePoint,
    PointPairInterval,
    PointSetQ4Constraint,
    PointSetObservabilityReport,
    PointSetOBSQ4Extractor,
    extract_layer_obs_q4_pointset,
)

__all__ = [
    "LayerOBSConfig",
    "Q4ObservabilityConstraint",
    "ObservabilityReport",
    "LayerOBSQ4Extractor",
    "extract_layer_obs_q4",
    "PointSetOBSConfig",
    "ScenePoint",
    "PointPairInterval",
    "PointSetQ4Constraint",
    "PointSetObservabilityReport",
    "PointSetOBSQ4Extractor",
    "extract_layer_obs_q4_pointset",
]
