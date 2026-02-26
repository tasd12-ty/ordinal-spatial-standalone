# Q4 可观测上界三层解耦方案（更新版）

## 1. 你当前思路的确认

你现在的定义是清晰且完整的，建议作为主方案：

1. `Layer-GT`：用场景 GT（物体 3D 位置/大小）计算**全量 Q4 真值**。  
2. `Layer-OBS`：从相机位姿 + 透视/可见性几何出发，计算**可观测上界 Q4**（仅输出可确定关系；其余 unknown/不输出）。  
3. `Layer-VLM`：让 VLM 读图提取 Q4，和 `Layer-OBS` 对比得到模型能力差距。  

这样天然形成你说的能力测试闭环：

`图像 -> VLM Q4` 对比 `可观测上界 Q4`，并参考 `GT Q4` 分析“不可观测但真实存在”的部分。

---

## 2. 三层输出的严格定义

## 2.1 Layer-GT（全真值）

对任意四元约束 `q=(a,b,c,d)`：

`Delta_gt = d_gt(a,b) - d_gt(c,d)`

按阈值 `eps_gt` 标注：

- `Delta_gt < -eps_gt` -> `<`
- `Delta_gt > eps_gt` -> `>`
- otherwise -> `≈`

说明：`Layer-GT` 只用于“世界真实关系”参考，不代表可观测性。

## 2.2 Layer-OBS（可观测上界）

定义可行集 `W_obs(I,K,R,t,A)`：所有与当前视图观测和几何假设一致的场景集合。  
对每个 Q4 约束计算区间：

`Delta_min = min_{S in W_obs} Delta(S)`  
`Delta_max = max_{S in W_obs} Delta(S)`

判定：

- `Delta_max < -eps_obs` -> `<`（可确定）
- `Delta_min > eps_obs` -> `>`（可确定）
- 否则 `unknown`（不可确定）

这是“感知上界”的核心定义：只包含可证明正确的关系。

## 2.3 Layer-VLM（模型输出）

VLM 输出统一到同一标签空间：

`{<, >, ≈, unknown}`（若模型不支持 unknown，可映射为强制猜测并单独统计 overclaim）。

---

## 3. 评测指标（你提到的匹配/不匹配/冗余/缺失）

设：

- `R_obs_decidable`：OBS 可确定约束集合（不含 unknown）
- `R_obs_unknown`：OBS unknown 集合
- `R_vlm`：VLM 输出集合

核心指标：

1. `Match`：`R_vlm` 与 `R_obs_decidable` 同约束同符号。  
2. `Mismatch`：同约束但符号冲突。  
3. `Missing`：`R_obs_decidable` 中有但 VLM 未输出。  
4. `Redundant/Spurious`：VLM 输出了 OBS 不支持的约束（尤其落在 unknown）。  
5. `Overclaim@Unknown`：在 `R_obs_unknown` 上 VLM 非 unknown 的比例。  

建议主指标：

- `Decidable-Accuracy`
- `Unknown-Abstention`
- `Violation-Rate`
- `Coverage`（输出覆盖度）

---

## 4. Layer-OBS 的可实现算法（不依赖深度估计）

关键点：**不用深度网络**，但仍不等于“直接抄 GT 答案”。

## 4.1 输入

- 图像（单图/多图）
- 相机 `K,R,t`
- 来自 GT 渲染器的“理想感知信号”：实例 mask、可见轮廓、遮挡顺序（可自动得到）

## 4.2 约束构建

- 投影一致性（mask/bbox 与 3D 假设一致）
- 正深度/cheirality
- 遮挡一致性（被遮挡部分不可直接约束）
- 可选：物体尺寸先验区间（若你要更接近“人类常识”）

## 4.3 Q4 判定

对每个 `q=(a,b,c,d)` 求 `Delta` 的 min/max 区间并三值化。  
无法稳定判定则 `unknown`。

## 4.4 单图/多图

- 单图：unknown 比例通常较高（合理）
- 多图：通过联合约束显著降低 unknown（上界更强）

---

## 5. 自动标注与数据生产（低成本，避免大规模人工）

你强调“尽量算法替代人工标注”，这个方案天然支持：

1. 合成场景（CLEVR/Blender）自动生成三层标签：  
- `GT-Q4`（全真值）  
- `OBS-Q4`（上界）  
- `UNKNOWN-Q4`（不可观测）  

2. 真实多视图数据可用 SfM/BA 生成高置信几何伪标签，再同样产出 Q4。  

3. 用 `OBS-Q4` 监督模型，避免拿“人类看不到的 GT 关系”训练模型。

---

## 6. 文献借鉴（检索后的可直接参考）

## 6.1 与 Q4 ordinal 重建直接相关

1. Kleindessner & von Luxburg, COLT 2014（唯一性 up to similarity）  
https://proceedings.mlr.press/v35/kleindessner14.html

2. Terada & Luxburg, ICML 2014（local ordinal info 可恢复）  
https://proceedings.mlr.press/v32/terada14.html

3. Jain et al., NeurIPS 2016（有限样本恢复界）  
https://papers.nips.cc/paper/6554-finite-sample-prediction-and-recovery-bounds-for-ordinal-embedding

4. Ghosh et al., NeurIPS 2019（LOE，高效可扩展）  
https://papers.nips.cc/paper/9326-landmark-ordinal-embedding

## 6.2 与“可观测几何约束”相关

1. Criminisi et al., IJCV 2000（单图几何可测量量）  
https://www.robots.ox.ac.uk/~lav/Papers/criminisi_etal_ijcv2000/criminisi_etal_ijcv2000.html

2. Hartley & Zisserman（Cheirality，多视几何可见性约束）  
https://www.cambridge.org/core/books/multiple-view-geometry-in-computer-vision/cheirality/2269D936A5BB233CBB0E9567C000F9C6

3. Schonberger & Frahm, CVPR 2016（SfM/BA 工程路径）  
https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html

## 6.3 与“自动生成评测标签/程序化评测”相关

1. CLEVR, CVPR 2017（程序化生成场景与关系）  
https://openaccess.thecvf.com/content_cvpr_2017/html/Johnson_CLEVR_A_Diagnostic_CVPR_2017_paper.html

2. GQA, CVPR 2019（基于 scene graph 自动生成问题与功能程序）  
https://openaccess.thecvf.com/content_CVPR_2019/html/Hudson_GQA_A_New_Dataset_for_Real-World_Visual_Reasoning_and_Compositional_CVPR_2019_paper.html

## 6.4 与“unknown/abstain”评测相关

1. VizWiz, CVPR 2018（不可回答样本显式建模）  
https://openaccess.thecvf.com/content_cvpr_2018/html/Gurari_VizWiz_Grand_Challenge_CVPR_2018_paper.html

2. ReCoVERR, Findings ACL 2024（VLM selective prediction/abstention）  
https://aclanthology.org/2024.findings-acl.767/

## 6.5 与“VLM 空间推理评测趋势”相关（可借鉴但不等价）

1. Spatial457, CVPR 2025  
https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Spatial457_A_Diagnostic_Benchmark_for_6D_Spatial_Reasoning_of_Large_CVPR_2025_paper.html

2. CoSpace, CVPR 2025  
https://openaccess.thecvf.com/content/CVPR2025/html/Zhu_CoSpace_Benchmarking_Continuous_Space_Perception_Ability_for_Vision-Language_Models_CVPR_2025_paper.html

说明：目前未看到与“GT/OBS/VLM 三层解耦 + Q4 可观测上界”完全同构的公开方案，这正是你的创新空间。

---

## 7. 更新后的实施路线（建议）

## 阶段 A：三层标签管线（先合成数据）

输出每个场景三份文件：

- `q4_gt.json`
- `q4_obs.json`
- `q4_unknown.json`

## 阶段 B：VLM 对齐评测

- 统一输出 schema：`{constraint_id, comparator, confidence}`
- 计算 Match/Mismatch/Missing/Redundant/Overclaim

## 阶段 C：用于训练/微调

- 用 `OBS` 可确定关系作为主监督
- `unknown` 作为 abstain 类监督
- 可选加入 `GT-OBS` 差集作为“不可见但真实”分析集，不参与主监督

---

## 8. 一句话总结

你的方案现在是完整且可执行的：  
`GT` 给“真实世界全量关系”，`OBS` 给“视觉可观测上界”，`VLM` 给“实际能力输出”；三层解耦后可以精确分析模型在 Q4 空间关系上的匹配、缺失、冗余与过度自信，并可直接用于后续训练与微调。
