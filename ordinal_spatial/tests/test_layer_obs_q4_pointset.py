"""
点集级 Layer-OBS Q4 提取器单元测试。
"""

from pathlib import Path
import json

from ordinal_spatial.observability import (
    PointSetOBSConfig,
    extract_layer_obs_q4_pointset,
)


def _load_scene(scene_id: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    meta_path = root / "data" / "metadata" / f"{scene_id}.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_pointset_single_view_basic():
    """单视角应输出点索引与合法 Q4 结构。"""
    scene = _load_scene("n04_000")
    cfg = PointSetOBSConfig(mode="single_view", point_template="sparse", max_points_total=80)
    rep = extract_layer_obs_q4_pointset(scene, cfg)

    assert rep.stats["n_points"] > 0
    assert rep.stats["n_point_pairs"] > 0
    assert rep.stats["n_q4_total"] >= 0

    valid = {"<", ">", "unknown"}
    assert all(c.comparator in valid for c in rep.constraints)


def test_pointset_multi_view_basic():
    """多视角模式应能运行并给出支持视角信息。"""
    scene = _load_scene("n04_000")
    cfg = PointSetOBSConfig(mode="multi_view", point_template="sparse", max_points_total=80)
    rep = extract_layer_obs_q4_pointset(scene, cfg)

    assert rep.stats["n_points"] > 0
    assert rep.stats["n_point_pairs"] > 0
    if rep.constraints:
        assert isinstance(rep.constraints[0].support_views, list)


def test_pointset_drop_unknown():
    """drop_unknown=True 后，输出约束不应含 unknown。"""
    scene = _load_scene("n04_000")
    cfg = PointSetOBSConfig(
        mode="multi_view",
        point_template="sparse",
        max_points_total=80,
        drop_unknown=True,
    )
    rep = extract_layer_obs_q4_pointset(scene, cfg)
    assert all(c.comparator in {"<", ">"} for c in rep.constraints)


def test_pointset_max_points_limit():
    """应遵守 max_points_total 限制。"""
    scene = _load_scene("n05_000")
    cfg = PointSetOBSConfig(mode="single_view", point_template="dense", max_points_total=12)
    rep = extract_layer_obs_q4_pointset(scene, cfg)
    assert rep.stats["n_points"] <= 12

