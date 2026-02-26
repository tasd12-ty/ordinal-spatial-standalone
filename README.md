# ORDINAL-SPATIAL Standalone

可独立运行的 ORDINAL-SPATIAL 评测与约束提取仓库，包含：
- `ordinal_spatial/` 核心代码
- `ordinal_spatial/image_generation/` Blender 渲染资源（内置）
- `data/` 示例数据（单视角/多视角图像 + metadata + index）

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 常用运行命令

### 1) 生成并渲染数据（Blender 5.0+）
```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.generate_and_render \
  --output-dir ./results \
  --blender-path /path/to/blender \
  --min-objects 3 --max-objects 4 --scenes-per-count 2 --samples 16
```

### 2) 单视角 VLM 约束提取
```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.extract_vlm_single \
  --benchmark-dir ./data \
  --split test_iid \
  --max-scenes 1 \
  --model <model_name> \
  --api-base http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --output-dir ./results/vlm_single
```

### 3) 多视角 VLM 约束提取
```bash
PYTHONPATH=. python3 -m ordinal_spatial.scripts.extract_vlm_multi \
  --benchmark-dir ./data \
  --split test_iid \
  --max-scenes 1 \
  --model <model_name> \
  --api-base http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --output-dir ./results/vlm_multi
```

## 数据入口说明（已简化）

`extract_vlm_single.py` / `extract_vlm_multi.py` 现在支持两种输入方式：
1. `benchmark_dir/splits/<split>.json`（优先）
2. 若 split 不存在，自动回退到 `benchmark_dir/index.json`（自动字段映射）

因此你可以直接用仓库自带 `data/index.json`，无需手动转换 `splits/test_iid.json`。

## 文档

- 中文部署说明：`ordinal_spatial/DEPLOY_SERVER_CN.md`
- 中文快速开始：`ordinal_spatial/QUICKSTART_CN.md`
- 核心模块说明：`ordinal_spatial/README.md`
python generate_questions.py
```

The file `output/CLEVR_questions.json` will then contain questions for the generated images.

You can [find more details about question generation here](question_generation/README.md).

## Additional Modules

### ORDINAL-SPATIAL Benchmark

This repository also includes the **ORDINAL-SPATIAL** module for evaluating Vision-Language Models on ordinal spatial reasoning tasks. See [ordinal_spatial/README.md](ordinal_spatial/README.md) for details.

```bash
# Quick start
pip install -r ordinal_spatial/requirements.txt
python -m ordinal_spatial.scripts.generate_dataset --small --output-dir ./data
```

## Project Structure

```
clevr-dataset-gen/
├── image_generation/              # Blender-based image rendering
│   ├── render_images.py           # Main rendering script (version-aware)
│   ├── utils.py                   # Blender utilities (version-aware)
│   ├── collect_scenes.py          # Scene collection utility
│   ├── create_base_scene_blender5.py   # Generate v5 base scene
│   ├── create_materials_blender5.py    # Generate v5 materials
│   ├── create_shapes_blender5.py       # Generate v5 shapes
│   ├── setup_blender5.sh          # One-click Blender 5.0 setup
│   ├── README.md                  # Image generation guide
│   ├── README_BLENDER5.md         # Blender 5.0 compatibility guide
│   └── data/
│       ├── base_scene.blend       # Scene for Blender 2.78
│       ├── base_scene_v5.blend    # Scene for Blender 5.0+
│       ├── properties.json        # Object property definitions
│       ├── CoGenT_A.json          # CoGenT condition A
│       ├── CoGenT_B.json          # CoGenT condition B
│       ├── materials/             # Materials for Blender 2.78
│       ├── materials_v5/          # Materials for Blender 5.0+
│       ├── shapes/                # Shapes for Blender 2.78
│       └── shapes_v5/             # Shapes for Blender 5.0+
│
├── question_generation/           # Question synthesis
│   ├── generate_questions.py      # Main question generation script
│   ├── question_engine.py         # Template processing engine
│   ├── metadata.json              # Functional programming language specs
│   ├── synonyms.json              # Natural language synonyms
│   ├── README.md                  # Question generation guide
│   └── CLEVR_1.0_templates/       # Question templates (~9 files)
│       ├── zero_hop.json          # Direct attribute queries
│       ├── one_hop.json           # Single relation queries
│       ├── two_hop.json           # Two relation queries
│       ├── three_hop.json         # Three relation queries
│       ├── comparison.json        # Attribute comparison
│       ├── compare_integer.json   # Count comparison
│       ├── same_relate.json       # Same-attribute queries
│       ├── single_and.json        # AND logic queries
│       └── single_or.json         # OR logic queries
│
├── ordinal_spatial/               # Spatial reasoning benchmark module
│   ├── dsl/                       # Domain-Specific Language
│   │   ├── schema.py              # Core data models
│   │   ├── predicates.py          # Spatial predicates
│   │   └── comparators.py         # Comparison functions
│   ├── evaluation/                # Metrics and consistency checking
│   │   ├── metrics.py             # Evaluation metrics
│   │   └── consistency.py         # Consistency checker
│   ├── generation/                # Constraint and dataset generation
│   │   ├── constraint_extractor.py
│   │   ├── degeneracy_checker.py
│   │   └── difficulty_control.py
│   ├── baselines/                 # Baseline implementations
│   │   ├── oracle.py              # Oracle baseline
│   │   ├── vlm_direct.py          # Direct VLM baseline
│   │   ├── embedding.py           # Embedding baseline
│   │   └── hybrid.py              # Hybrid baseline
│   ├── agents/                    # VLM constraint extraction agents
│   │   ├── vlm_constraint_agent.py    # VLM agent (Task-2/3)
│   │   ├── blender_constraint_agent.py # Blender agent (Task-1)
│   │   ├── cli.py                 # Command-line interface
│   │   └── prompts/               # Agent prompts
│   ├── prompts/                   # VLM prompt templates
│   ├── tasks/                     # Evaluation task runners (T1/T2/T3)
│   ├── scripts/                   # CLI tools
│   │   ├── generate_dataset.py    # Dataset generation
│   │   ├── run_baseline.py        # Run baselines
│   │   ├── evaluate.py            # Evaluation script
│   │   └── visualize.py           # Visualization
│   ├── tests/                     # Unit tests
│   └── README.md                  # Module documentation
│
├── images/                        # Example rendered images
├── CLAUDE.md                      # AI assistant guide
├── CLEVR数据集生成工具完整报告.md   # Complete Chinese documentation
├── LICENSE                        # BSD License
└── README.md                      # This file
```

## Documentation

- [Image Generation Guide](image_generation/README.md)
- [Blender 5.0 Compatibility Guide](image_generation/README_BLENDER5.md)
- [Question Generation Guide](question_generation/README.md)
- [ORDINAL-SPATIAL Benchmark](ordinal_spatial/README.md)
- [Complete Chinese Documentation](CLEVR数据集生成工具完整报告.md)

## License

This project is licensed under the BSD License - see the [LICENSE](LICENSE) file for details.
