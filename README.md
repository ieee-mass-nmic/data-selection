# PCU-Select：从头复现

GPU 服务器的安装、数据审查与主实验入口见[安装与启动命令](docs/gpu_quickstart.md)。

本仓库实现 PCU-Select 的数据准备、离线效用学习、条件选数、目标微调和任务评估。包含源码、配置、测试、实验指引和论文参考；数据、模型与运行产物由各阶段生成。

完整实验矩阵、指标定义和逐项命令见 [实验运行指引](scripts/experiments/README.md)。`paper/AAAI27.pdf` 与 `paper/supplementary.pdf` 是论文参考，`paper/Sections/` 用于核对实验协议；此目录不提供论文排版工程及旧结果图表。

## 环境和外部产物目录

从本目录执行命令。Python 3.10+；建议使用 3.11。`requirements.lock` 是原 macOS ARM CPU 环境的固定版本记录，GPU 机器需要安装适配 CUDA 的 PyTorch、FlashAttention-2，并另存实际依赖版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,viz,data]'
export PCU_HOME="$HOME/.cache/pcu-select-repro"
export HF_HOME="$PCU_HOME/huggingface"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PCU_HOME"
```

云服务器上把 `PCU_HOME` 改为独立的数据盘目录，避免与旧实验混用。论文目标训练需要 **8 张 H20-96GB**、bfloat16、FlashAttention-2；CPU 小模型检查不代表论文规模或成本复现。HumanEval 还需要 Docker 和 `python:3.11-slim` 镜像。

## 开发时可选的验证

```bash
OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider
python -m ruff check --no-cache src tests scripts
python -m mypy --cache-dir "$PCU_HOME/checks/mypy"
OMP_NUM_THREADS=1 python scripts/smoke_pipeline.py \
  --workdir "$PCU_HOME/runs/smoke-001"
```

smoke 在本地创建小模型，真实执行特征与梯度提取、短更新、scorer、选数、目标微调和生成式评估，不需要下载 7B 模型。重复运行请换新的工作目录。

## 准备数据

默认配置可直接使用，无需额外模型清单。访问 Llama-2 需要相应模型权限。

```bash
python scripts/run_pipeline.py \
  --config configs/pipeline/first_work.json --prepare-only
```

若需要固定模型版本，可选用下面的准备工具（先设置 `MODEL_REVISION` 为所用 backbone 的完整 commit SHA）：

```bash
python scripts/prepare_repro_models.py \
  --model-revision "${MODEL_REVISION:?请先设置完整模型commit}" \
  --cache-dir "$PCU_HOME/huggingface/hub" \
  --output-config "$PCU_HOME/configs/paper-pinned.json"
```

工具只下载所需权重，将配置改为本地模型路径，并记录版本；不计算文件哈希。使用时把后续 `--config` 换为生成的配置，逐项实验的 `MODEL` 和 `SEMANTIC_MODEL` 也使用其中的本地路径。GPU 环境安装完成后，可用 `python -m pip freeze` 保存实际依赖版本。

数据从固定公开版本重新构建，默认写入 `$PCU_HOME/data/seven-sources-v2`。FLAN 使用固定版本的全部 2,157 个分片计算分层比例，过滤后仅同分层回填。候选池配额为 FLAN/OpenOrca/Tulu/OASST1/CodeAlpaca/Dolly/WizardLM = 130k/85k/50k/5k/15k/10k/5k。OASST1、CodeAlpaca 和 Dolly 的原始数据量与过滤后可用量限制了各自配额；当前代码和附录使用同一套 300k 配额。

数据准备后须完成[语义邻居审查流程](scripts/experiments/README.md#2-数据准备)。默认采用 `adjudicated`，每个测试项的 top-20 邻居均须有裁决，未决或确认重叠均不允许进入论文训练。完整流水线、严格实验入口和主实验脚本使用同一要求。

完成审查后运行只读就绪检查：

```bash
python scripts/paper/check_data_readiness.py \
  --config configs/pipeline/first_work.json \
  --output "$PCU_HOME/checks/data-readiness.json"
```

## 执行实验

单次完整流水线运行 PCU 离线阶段及指定 PEFT/task 的目标训练，输出标准 `ResultRow`、逐例预测、适配器、成本和启动/结束记录：

```bash
python scripts/run_pipeline.py \
  --config configs/pipeline/first_work.json \
  --workdir "$PCU_HOME/runs/full-001"
python scripts/experiments/report_supplementary.py \
  --results "$PCU_HOME/runs/full-001/results.jsonl" \
  --out-dir "$PCU_HOME/runs/full-001/reports"
```

完整论文还需 Random/RDS+/Influence/LESS、E1–E5、动机、标签预算及池规模实验。按[逐项运行指引](scripts/experiments/README.md)使用另一个新工作目录，从公共离线阶段开始；不要把完整流水线运行当作整篇论文实验已完成。

汇总读取运行生成的逐例预测、完整种子矩阵和实际设备计时，并关联启动参数及源码快照。仓库未附论文历史运行产物；论文数值需由对应原始记录或重新执行实验验证。
