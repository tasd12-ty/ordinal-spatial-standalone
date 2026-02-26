# 感知上界与矢量化重建完整方案（单图/多图）

## 1. 目标与范围

构建一个几何可观测上界系统，回答两个问题：

- 给定单张或多张图像，哪些相对约束是可证明可判定的？
- 能否从结构化相对约束恢复一个规范化的矢量场景表示？

第一阶段范围：

- 小场景 `3-5` 个物体。
- 仅相对约束，不依赖绝对米制尺度。
- 输出可直接与 VLM 结果做逐条对比。

## 2. 感知上界定义（核心）

给定：

- 图像集合 `I={I_v}`
- 相机参数 `K_v, R_v, t_v`
- 几何假设集 `A`（如重力/地面、非穿透、可见性一致）

定义可行场景集合：

`W(I,K,R,t,A) = {S | S 与观测和假设一致}`

对任意约束 `c(S) <= 0`：

- `entailed`（必真）：`max_{S in W} c(S) <= 0`
- `refuted`（必假）：`min_{S in W} c(S) > 0`
- `unknown`（不可判定）：其余情况

三值结果即“感知上界输出”。

## 3. 统一结构化约束输出

建议统一二元/三元/四元约束为同一 schema：

```json
{
  "constraint_id": "q4_dist_ab_cd_lt",
  "arity": 4,
  "type": "distance_compare",
  "objects": ["A", "B", "C", "D"],
  "expression": "dist(A,B)-dist(C,D) <= -eps",
  "eps": 0.01,
  "status": "entailed",
  "margin": 0.12,
  "support_views": ["view_0", "view_2"],
  "assumption_profile": "A1",
  "solver_certificate": {
    "g_min": -0.36,
    "g_max": -0.12,
    "delta": 1e-4
  }
}
```

建议支持的约束类型：

- `axial_order`: `x(A)-x(B)<=-eps`（含 `y/z`）
- `depth_order`: `z(A)-z(B)<=-eps`
- `distance_compare`: `d(A,B)-d(C,D)<=-eps`
- `size_compare`: `s(A)-s(B)<=-eps`
- `size_distance`: `d(A,B)-k*s(C)<=-eps`
- `angle_compare`: `angle(A,B,C)-angle(D,E,F)<=-eps`
- `topology`: disjoint/touch/overlap 对应不等式组

## 4. 观测建模

### 4.1 单图输入

从图像提取：

- 实例 mask / bbox / 关键点
- 遮挡线索（T-junction）
- 接触/支撑线索
- 相机内外参（若可用）

为每个物体建立变量：

- 位置 `p_i in R^3`
- 尺度 `s_i > 0`
- 可选姿态 `o_i`

单图约束包括：

- 投影一致性（mask/bbox 包络）
- 正深度约束（cheirality）
- 遮挡顺序约束
- 非穿透 + 支撑约束（按假设开关）

### 4.2 多图输入

多视角联合求解共享变量 `p_i, s_i, o_i`：

- 每个视角的重投影一致性
- 跨视角可见性一致性
- 可选三角化/BA 残差约束

效果：

- 显著收缩可行域 `W`
- 将更多 `unknown` 转为 `entailed/refuted`

## 5. 高阶约束提取（阶段1先不剪枝）

在 `n<=5` 时可全枚举候选：

- 二元：`O(n^2)`
- 三元：`O(n^3)`
- 四元：`O(n^4)`

示例：

- 四元距离比较：`c=||p_A-p_B||^2-||p_C-p_D||^2`
- 尺度-距离比较：`c=||p_A-p_B||^2-(k*s_A)^2`

对每条候选执行 `min/max over W`，输出三值状态。

## 6. 求解策略（先可用，再可证）

两层求解：

1. 快速层（工程效率）  
- 非线性优化 + 多随机初始化，先得到候选上下界。

2. 认证层（上界正确性）  
- delta-complete SMT / 区间分支定界 / 全局非线性规划。  
- 输出可认证 `g_min, g_max, delta`。

判定规则：

- 只有认证通过的约束可标记 `entailed/refuted`
- 其余一律降级为 `unknown`

## 7. 约束闭包与一致性

局部判定后做全局闭包：

- 反对称（`A<B` 不允许 `B<A`）
- 传递闭包（同类约束）
- 冲突检测与“回退 unknown”

最终输出：

- 一致的约束超图（hypergraph）
- 每条边附带 `status + margin + certificate`

## 8. 结构化约束 -> 矢量化场景重建

### 8.1 变量

`x={p_i,s_i,o_i}`。

### 8.2 约束编译

把结构化约束统一编译为不等式：

- `entailed` 作为硬约束
- 可选软约束用于噪声鲁棒

### 8.3 规范化（消除不唯一性）

相对约束对平移/旋转/尺度不变，需固定 gauge：

- 固定锚点：`p_1=(0,0,0)`
- 固定一条方向轴
- 固定一条参考距离为 `1`

### 8.4 规范解求解

两步：

1. 可行性：找任意满足约束的解  
2. 规范目标：最小化 `sum ||p_i||^2 + lambda*sum s_i^2`

输出：

- `canonical_scene_vector`
- 每个变量的可行区间（min/max）
- 基于区间宽度的不确定性评分

## 9. 与 VLM 对比的评测层

上界输出可直接对比 VLM，只需统一标签空间。

### 9.1 统一答案空间

- `entailed` -> `true`
- `refuted` -> `false`
- `unknown` -> `unknown/abstain`

### 9.2 指标

- `Decidable Accuracy`：仅在可判定子集（必真+必假）上算准确率
- `Unknown Abstention`：unknown 子集是否克制
- `Constraint Violation Rate`：输出内部逻辑冲突率
- `Upper-Bound Gap`：相对可判定上限的差距

### 9.3 回环一致性（可选）

1. VLM 输出结构化约束  
2. 用约束重建规范场景  
3. 从重建场景回算约束  
4. 统计回环一致性与几何违例

## 10. 假设分级（必须显式报告）

- `A0`：最弱投影几何约束
- `A1`：`A0 +` 重力/地面/支撑
- `A2`：`A1 +` 非穿透 + 更强形体先验

评测必须分 profile 报告，避免混淆不同“上界强度”。

## 11. 与当前仓库的落地映射

建议按目录增量实现：

1. `dsl/`  
- 增加三值结构化约束 schema（含 certificate）

2. `generation/`  
- 增加高阶候选约束枚举器（n<=5 全枚举）

3. `reconstruction/`  
- 增加 `min/max over W` 判定器  
- 增加 gauge fixing 与区间输出

4. `evaluation/`  
- 新增上界专用指标：
  `decidable_accuracy`, `unknown_abstention`, `violation_rate`, `upper_bound_gap`

5. `tasks/`  
- 增加任务入口：
  `single_view_upper_bound`, `multi_view_upper_bound`, `constraint_to_vector_scene`

## 12. 里程碑

### M1（单图，3物体）

- 实现 `A1` profile
- 支持二元 + 四元距离比较
- 输出三值结构化约束

### M2（单图，5物体）

- 增加 `size_distance` 与角度类约束
- 认证失败统一降级 `unknown`

### M3（多图，3-5物体）

- 多视角联合可行域
- 定量报告 unknown 比例下降

### M4（VLM 对比）

- 约束问答接口标准化
- 按约束类型与元数报告 Upper-Bound Gap

## 13. 风险与防护

风险：

- 非凸优化数值不稳定
- 局部最优导致“假确定”
- 未固定 gauge 导致重建漂移

防护：

- `entailed/refuted` 必须有认证证据
- 不确定即 `unknown`
- 强制输出 assumption profile + solver certificate

## 14. 交付物

每个场景输出三份文件：

1. `upper_bound_constraints.json`  
- 三值结构化约束 + 证据

2. `canonical_scene.json`  
- 规范化矢量场景 + 区间边界

3. `upper_bound_eval.json`  
- 与 VLM 可比指标 + 一致性报告

闭环流程：

`image(s) -> 可观测上界约束 -> 规范矢量场景 -> 与 VLM 对比评测`
