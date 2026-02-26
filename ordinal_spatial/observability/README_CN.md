# Layer-OBS Q4 判定器（中文说明）

本目录实现了 `Layer-OBS` 的四元关系判定器，用于输出“可观测上界”而非 GT 全真值。

当前实现聚焦**点级四元约束**：

- 每个物体被抽象为一个中心点
- 比较中心点距离的 Q4 关系
- 主线不依赖边级比较与边级约束提取

并新增了点集级扩展（与中心点模块解耦）：

- `q4_observability.py`：中心点版本
- `q4_pointset_observability.py`：多点（点集）版本

并且单视角默认不依赖深度图：

- 只使用 `pixel_coords[:2]` 做点距离比较
- 像素抖动默认为 `0`

## 1. 目标

对每个四元关系：

`d(A,B) ? d(C,D)`，`? in {<, >, unknown}`

仅在可证明稳定时输出 `<` 或 `>`，否则输出 `unknown`。

说明：

- 本项目当前主目标是评测 VLM 的“点级相对距离比较能力”。
- 依据四元序关系嵌入的思路，先用点级关系构建与评测即可，不把边级关系作为必要前提。

## 2. 输入

输入为场景 metadata（JSON），关键字段：

- `objects`: 物体 ID、尺寸、3D 坐标
- `views`: 每个视角的相机参数 + 每个物体 `pixel_coords`

示例路径：

- `data/metadata/n03_000.json`

## 3. 算法流程

1. 对每个对象对 `(i,j)`，在每个视角计算距离区间 `[L_ij, U_ij]`：
- `single_view`：直接用 2D 像素点距离
- `multi_view`：优先用相机位姿 + 2D 点做三角化；失败回退到多视角 2D 包络

2. 得到对象对区间后，再进入四元比较。

3. 对四元关系计算：

- `Delta_min = L_ab - U_cd`
- `Delta_max = U_ab - L_cd`

判定规则：

- `Delta_max < -epsilon` -> `<`
- `Delta_min >  epsilon` -> `>`
- else -> `unknown`

## 4. 输出

输出 JSON 包含：

- `stats`: 可判定/unknown 比例
- `object_index`: 物体索引（id 与图像中物体的对应信息）
- `q4`: 每条约束的 pair、判定结果、delta 区间、支持视角、理由

其中每条约束包含：

- `comparator`: `<` / `>` / `unknown`
- `status`: `decidable` / `unknown`

`object_index` 用于解决你关心的问题：

- `obj_0 / obj_1 / ...` 在图里分别对应哪个物体
- 每个物体在各视角下的 `pixel_coords`

## 5. 快速使用

方式一：Python API

```python
from ordinal_spatial.observability import LayerOBSConfig, extract_layer_obs_q4
import json

scene = json.load(open("data/metadata/n03_000.json", "r"))
cfg = LayerOBSConfig(mode="multi_view", epsilon=0.05)
report = extract_layer_obs_q4(scene, cfg)
print(report.stats)
```

方式二：CLI

```bash
python -m ordinal_spatial.scripts.extract_obs_q4 \
  --metadata data/metadata/n03_000.json \
  --output ./results/obs/n03_000_obs_q4.json \
  --mode multi_view
```

批量运行：

```bash
python -m ordinal_spatial.scripts.extract_obs_q4 \
  --metadata-dir data/metadata \
  --output ./results/obs/all_obs_q4.json \
  --mode single_view
```

## 6. 与三层解耦关系

- `Layer-GT`: 世界全真值（可见+不可见）
- `Layer-OBS`: 可观测上界（本模块）
- `Layer-VLM`: 模型输出

常见评测：

- Match / Mismatch / Missing / Redundant
- Overclaim@Unknown
