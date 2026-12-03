# GPU 服务器：从安装到单卡实验

默认使用一张 GPU、种子 0、每卡 batch 1、SDPA 和梯度检查点。显卡型号和数量不是普通运行的固定要求；显存不足时减小 batch/max length，或选择更小的模型。以下使用 Linux、Python 3.11 和 CUDA 12.8 的安装示例。

## 1. 安装环境

从仓库根目录执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[data,viz]'
python -m pip install sentencepiece
```

其他 CUDA 环境使用对应的 PyTorch wheel。不需要安装原 macOS 环境的 `requirements.lock`。默认 SDPA 不需要 FlashAttention；选择 `ATTN_IMPLEMENTATION=flash_attention_2` 时再安装匹配环境的 `flash-attn`。

## 2. 选择本次运行范围

```bash
export PCU_HOME=/data/pcu-select
export HF_HOME="$PCU_HOME/huggingface"
export WD="$PCU_HOME/runs/e1-single-001"
export CUDA_VISIBLE_DEVICES=0
export TASKS=gsm8k
export PEFTS=L-r8-qv
export METHODS="random pcu"
export SEEDS=0
export TARGET_WORLD_SIZE=1
export TARGET_BATCH_SIZE=1
export GRADIENT_ACCUMULATION_STEPS=8
export MAX_STEPS=1000
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PCU_HOME"
hf auth login
```

默认模型为 `meta-llama/Llama-2-7b-hf`，账户需有下载权限；可用 `MODEL` 指定本地路径或其他兼容模型。`SEMANTIC_MODEL` 也可指定本地模型。以上只运行 GSM8K、一个 PEFT、两种方法、一个种子，共两次目标训练。离线特征和高保真标签仍需要计算；单卡运行不会自动缩减候选池。

只有把 `humaneval` 加入 `TASKS` 时，才需要可用的 Docker，并提前执行 `docker pull python:3.11-slim`。其他任务不需要 Docker。

可继续设置：

| 环境变量 | 用途 / 普通模式默认值 |
| --- | --- |
| `TASKS` | 任务列表；默认四个任务 |
| `PEFTS` | PEFT 配置列表；默认五个 seen 配置 |
| `METHODS` | 方法列表；默认 random/rds_plus/grad_sim/less/pcu |
| `SEEDS` | 任意非负种子列表；默认 `0` |
| `BUDGETS` | 选数比例列表；默认 `0.10` |
| `TARGET_WORLD_SIZE` | 每次目标训练卡数；默认 `1` |
| `TARGET_BATCH_SIZE` | 每卡 batch；默认 `1` |
| `GRADIENT_ACCUMULATION_STEPS` | 累积步数；默认 `1` |
| `MAX_STEPS` / `MAX_LEN` | 更新步数 `1000` / 最大序列长度 `1024` |
| `EVAL_CAP` | 可选评估样本数上限；默认全量 |
| `DEVICE` / `DTYPE` | 默认 `cuda:0` / `bfloat16`；也可显式选 CPU / float32 |
| `ATTN_IMPLEMENTATION` | 默认 `sdpa`；可选 eager、flash_attention_2 |
| `FEATURE_BATCH_SIZE` | 特征阶段 batch；默认 `8` |
| `Q_HI_TOTAL` / `Q_HI_EVAL` | 高保真训练/评估标签预算；默认 10000 / 200 |
| `LESS_BATCH_SIZE` / `LESS_WARMUP_STEPS` | LESS batch（默认跟随目标 batch）/ warmup 步数（默认 200） |

有效 batch = 每卡 batch × 卡数 × 梯度累积步数。单卡 batch 1、累积 8 的有效 batch 为 8；不强制等于论文的 128。多卡训练内部启动 DDP，直接运行脚本即可。例如两卡可设置 `CUDA_VISIBLE_DEVICES=0,1 TARGET_WORLD_SIZE=2`；脚本不会自行改写用户或调度器的显卡可见性。

## 3. 预览和执行

```bash
DRY_RUN=1 bash scripts/run_main_e1.sh all
bash scripts/run_main_e1.sh data
bash scripts/run_main_e1.sh offline
# METHODS 包含 less 时执行：
# bash scripts/run_main_e1.sh less
bash scripts/run_main_e1.sh train
bash scripts/run_main_e1.sh report
```

也可以直接 `bash scripts/run_main_e1.sh all`；脚本按方法列表决定是否构建 PCU 标签/scorer 和 LESS。单独调用 `less` 会明确构建 LESS。各阶段保持第 2 节的环境变量一致。`DRY_RUN=1` 只打印命令，不建目录或加载模型。

普通运行会验证数据快照哈希、样本身份及训练/评估文本隔离，不要求全量人工语义审查。需要审查时设置 `REQUIRE_SEMANTIC_REVIEW=1`；`SEMANTIC_REVIEW_POLICY=screened` 要求完成邻居筛查但允许未裁决项，`adjudicated` 要求全部裁决。就绪报告区分 `ready` 和 `paper_ready`，记录实际审查状态；未做审查不会被标为论文就绪。审查流程见[详细指引](../scripts/experiments/README.md#2-数据准备)。

已有离线输入时可单独跑 `train`。基线不再要求高保真排序标签；缺少标签时排序指标写 null，目标任务评估仍照常执行。只看已完成的部分结果时直接跑 `report`，不会因剩余种子或条件未跑完而阻塞。单种子标准差留空，无匹配基线的条件不计算差值。

每次独立实验使用新的 `WD`，避免覆盖适配器或重复追加同一结果。此入口尚不支持断点续训。

## 4. 结果位置

```text
$PCU_HOME/data/seven-sources-v2/   候选池、sketch、评估集
$WD/results/E1.jsonl              实际运行条件与结果
$WD/reports/E1/coverage.json      计划、完成及缺失 cell 数量
$WD/reports/E1/                   总表、逐任务和逐 PEFT 汇总
$WD/figures/                      图表（部分结果带标记）
$WD/targets/                      适配器、逐例预测和评估输出
$WD/cost/                         实际设备分配及成本
$WD/data-readiness.json           当前验证范围和审查状态
```

## 5. 可选论文配方

`configs/pipeline/paper.json` 保留原 8 卡、3 种子配置。启动脚本使用 `RUN_PROFILE=paper` 显式启用严格校验；在未设置第 2 节运行覆盖变量的新终端中，可先预览：

```bash
RUN_PROFILE=paper DRY_RUN=1 bash scripts/run_main_e1.sh all
```

论文模式启用 `--paper-protocol`、完整语义裁决、8 卡、种子 0/1/2、每卡 batch 16、FlashAttention-2 和完整结果矩阵检查。与之不同的日常实验使用默认 flexible 模式；成本和结果始终按实际配置记录。

E2–E5 和附录入口见[详细实验指引](../scripts/experiments/README.md)。
