"""
Layer-OBS Q4 判定器单元测试。

重点验证：
1) 能在 metadata 上正常生成结构化结果
2) 单图与多图模式行为合理
3) 配置项（如 drop_unknown）生效
"""

from pathlib import Path
import json

from ordinal_spatial.observability import (
    LayerOBSConfig,
    extract_layer_obs_q4,
)


def _load_scene(scene_id: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    meta_path = root / "data" / "metadata" / f"{scene_id}.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_q4_obs_single_vs_multi_view():
    """单图/多图模式都应产出合法 Q4 结构化结果。"""
    scene = _load_scene("n04_000")

    rep_single = extract_layer_obs_q4(scene, LayerOBSConfig(mode="single_view"))
    rep_multi = extract_layer_obs_q4(scene, LayerOBSConfig(mode="multi_view"))

    # 4 物体且 disjoint_pairs_only=True 时，Q4 数应为 3
    assert rep_single.stats["n_q4_total"] == 3
    assert rep_multi.stats["n_q4_total"] == 3

    valid_labels = {"<", ">", "unknown"}
    assert all(c.comparator in valid_labels for c in rep_single.constraints)
    assert all(c.comparator in valid_labels for c in rep_multi.constraints)
    assert (
        rep_single.stats["n_q4_decidable"] + rep_single.stats["n_q4_unknown"]
        == rep_single.stats["n_q4_total"]
    )
    assert (
        rep_multi.stats["n_q4_decidable"] + rep_multi.stats["n_q4_unknown"]
        == rep_multi.stats["n_q4_total"]
    )


def test_q4_obs_drop_unknown():
    """drop_unknown=True 时，输出不应包含 unknown。"""
    scene = _load_scene("n04_000")
    cfg = LayerOBSConfig(mode="multi_view", drop_unknown=True)
    report = extract_layer_obs_q4(scene, cfg)

    assert all(c.comparator in {"<", ">"} for c in report.constraints)


def test_q4_obs_three_objects_has_no_disjoint_q4():
    """当仅 3 个物体且要求 disjoint pair 时，不会产生 Q4。"""
    scene = _load_scene("n03_000")
    report = extract_layer_obs_q4(scene, LayerOBSConfig(mode="single_view"))
    assert report.stats["n_q4_total"] == 0


def test_q4_obs_has_object_index():
    """输出应包含 object_index，便于图像中的 ID 对齐。"""
    scene = _load_scene("n04_000")
    report = extract_layer_obs_q4(scene, LayerOBSConfig(mode="single_view"))
    rep = report.to_dict()
    assert "object_index" in rep
    assert len(rep["object_index"]) == report.stats["n_objects"]
    assert all("id" in x for x in rep["object_index"])
