# ORDINAL-SPATIAL Standalone

可独立运行的 ORDINAL-SPATIAL 仓库，包含：

- `ordinal_spatial/`：核心代码
- `data/`：示例数据（`images/`, `metadata/`, `index.json`, `by_count/`）

本 README 是当前可复现流程的完整运行指南。

## 1. 环境要求

- Python 3.10+
- 可访问模型服务（OpenRouter 或本地 OpenAI-compatible 服务）
- 若要重渲染数据：Blender 5.0+

## 2. 安装

在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 3. 数据入口规则（已支持自动回退）

`extract_vlm_single.py` 与 `extract_vlm_multi.py` 按以下顺序加载数据：

1. `data/splits/<split>.json`（优先）
2. 若不存在，自动回退 `data/index.json`（脚本自动字段映射）

所以即使没有 `data/splits/test_iid.json` 也可以直接运行。

## 4. 核心参数说明

- `--split`：数据子集名称（例如 `test_iid`、`test_iid_2percount`）
- `--max-scenes`：最多处理场景数
  - `--max-scenes 1`：冒烟测试
  - 不写该参数：处理该 split 全部场景

## 5. 先跑一个最小测试（单视角）

```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.extract_vlm_single \
  --benchmark-dir ./data \
  --split test_iid \
  --max-scenes 1 \
  --model bytedance-seed/seed-1.6-flash \
  --api-base https://openrouter.ai/api/v1 \
  --api-key <YOUR_OPENROUTER_KEY> \
  --output-dir ./results/vlm_single_smoke
```

## 6. 按“每种物体数量跑 2 个场景”构建 split

从 `data/by_count/3_objects.json` 到 `data/by_count/10_objects.json` 各取 2 个样本：

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path("./data")
out = root / "splits" / "test_iid_2percount.json"
out.parent.mkdir(parents=True, exist_ok=True)

items = []
for n in range(3, 11):
    p = root / "by_count" / f"{n}_objects.json"
    data = json.load(open(p))[:2]
    for x in data:
        items.append({
            "scene_id": x.get("scene_id"),
            "single_view_image": x.get("single_view_image", x.get("single_view", "")),
            "multi_view_images": x.get("multi_view_images", x.get("multi_view", [])),
            "metadata_path": x.get("metadata_path", x.get("metadata", "")),
        })

json.dump(items, open(out, "w"), ensure_ascii=False, indent=2)
print("wrote", out, "count=", len(items))
PY
```

## 7. 批量运行（单视角 / 多视角）

单视角：

```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.extract_vlm_single \
  --benchmark-dir ./data \
  --split test_iid_2percount \
  --model bytedance-seed/seed-1.6-flash \
  --api-base https://openrouter.ai/api/v1 \
  --api-key <YOUR_OPENROUTER_KEY> \
  --output-dir ./results/vlm_single_seed16_2percount \
  --save-every 1 --delay 0.2
```

多视角：

```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.extract_vlm_multi \
  --benchmark-dir ./data \
  --split test_iid_2percount \
  --model bytedance-seed/seed-1.6-flash \
  --api-base https://openrouter.ai/api/v1 \
  --api-key <YOUR_OPENROUTER_KEY> \
  --output-dir ./results/vlm_multi_seed16_2percount \
  --save-every 1 --delay 0.2
```

## 8. 使用本地部署模型（vLLM / OpenAI-compatible）

将 `--api-base` 指向本地服务，例如：

```bash
--api-base http://127.0.0.1:8000/v1 --api-key dummy
```

其余命令不变。

## 9. 输出文件位置

- 单视角：
  - `results/.../<split>_vlm_single.json`
  - `results/.../<split>_vlm_single_errors.json`（若有）
- 多视角：
  - `results/.../<split>_vlm_multi.json`
  - `results/.../<split>_vlm_multi_errors.json`（若有）

## 10. 常见问题

- `ModuleNotFoundError: No module named 'ordinal_spatial'`
  - 在仓库根目录运行，并加 `PYTHONPATH=.`
- `Split file not found`
  - 可直接使用 `index.json` 回退；也可按上面步骤生成 `data/splits/*.json`
- 连通 OpenRouter 时报连接异常（代理相关）
  - 可临时清空代理变量后再运行：
  - `env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy -u NO_PROXY -u no_proxy <your_command>`

## 11. 重渲染数据（可选）

```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.generate_and_render \
  --output-dir ./results \
  --blender-path /path/to/blender \
  --min-objects 3 --max-objects 4 --scenes-per-count 2 --samples 16
```

---

更多模块文档：

- `ordinal_spatial/README.md`
- `ordinal_spatial/QUICKSTART_CN.md`
- `ordinal_spatial/DEPLOY_SERVER_CN.md`
