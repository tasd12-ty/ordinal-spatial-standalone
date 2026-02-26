# Layer-OBS 点集级 Q4 判定器（中文说明）

本文件对应模块：

- `observability/q4_pointset_observability.py`

它与中心点版本 `q4_observability.py` 解耦，目标是做**多点表示**下的四元关系提取。

## 1. 目标

输出点级四元关系：

- `d(p_i,p_j) ? d(p_k,p_l)`，`? ∈ {<, >, unknown}`

其中点 `p_*` 来自各物体的点集模板（`sparse` / `dense`）。

## 2. 与中心点版本区别

- 中心点版：每物体 1 个点（中心）
- 点集版：每物体多个点（中心 + 关键点/稠密点）
- 两者输出结构都支持 `pair1/pair2/comparator/delta`，但点集版的实体是“点 ID”

## 3. 点集生成

配置项 `point_template`：

- `sparse`（默认）：中心 + 轴向关键点（约束规模更可控）
- `dense`：按形状生成更密的点（约束更多）

并使用物体 `3d_coords/rotation/size` 生成世界点，再投影到视角下得到 2D 点。

默认不使用 metadata 中心点做强制对齐（`align_to_metadata_centers=False`），
以避免当 metadata 与图像存在漂移时产生可视化错位。

## 4. 区间与判定

对每个点对距离生成区间 `[L,U]`：

- `single_view`：单视角 2D 点距离，区间退化为 `[d,d]`
- `multi_view`：多视角 2D 距离包络 `[min(d_v), max(d_v)]`

Q4 判定：

- `delta_min = L_1 - U_2`
- `delta_max = U_1 - L_2`
- `delta_max < -epsilon -> <`
- `delta_min >  epsilon -> >`
- 否则 `unknown`

## 5. 输出结构

- `point_index`: 点 ID、所属物体、3D 坐标、各视角像素坐标
- `q4`: 点级四元关系结果
- `stats`: 点数、点对数、Q4 数量与可判定比例

## 6. 快速使用

Python API：

```python
from ordinal_spatial.observability import PointSetOBSConfig, extract_layer_obs_q4_pointset
import json

scene = json.load(open("data/metadata/n04_000.json", "r"))
cfg = PointSetOBSConfig(mode="single_view", point_template="sparse")
report = extract_layer_obs_q4_pointset(scene, cfg)
print(report.stats)
```

CLI：

```bash
python -m ordinal_spatial.scripts.extract_obs_q4_pointset \
  --metadata data/metadata/n04_000.json \
  --output ./results/obs/n04_000_obs_q4_pointset.json \
  --mode single_view \
  --point-template sparse
```

如需复现旧行为（对齐 metadata 中心点）可加：

```bash
--align-to-metadata-centers
```

## 7. 可视化审查（框 + 标识 + Q4 连线）

可将 report 渲染成可审查图像：

```bash
python -m ordinal_spatial.scripts.visualize_obs_q4_pointset \
  --metadata data/metadata/n04_000.json \
  --report results/obs_n04_000_pointset_single.json \
  --output-dir results/vis_n04_000_pointset_single \
  --max-constraints 12
```

输出内容：

- `*_overview.png`: 物体框 + 物体 ID + 点位
- `*_q4_XXX_*.png`: 单条 Q4 高亮连线（pair1/pair2）
- `manifest.json`: 每个视角导出的文件清单与数量统计

可选参数：

- `--fg-threshold`: 前景阈值（默认 `18.0`）
- `--min-component-area`: 连通域最小面积（默认 `80`）
