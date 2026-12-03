# GPU 服务器：从安装到主实验 E1

以下按 Linux、Python 3.11、CUDA 12.8 开发环境、8 张 H20-96GB 编写。服务器需已有 NVIDIA 驱动和可用的 Docker；当前用户可以直接运行 `docker`。CUDA Toolkit（含 nvcc）用于安装 FlashAttention，PyTorch wheel 不包含完整编译工具链。

所有命令从上传后的 `data-selection-repro` 根目录执行。把示例数据盘路径 `/data/pcu-select` 改为自己的可写目录即可。

## 1. 安装 Python 环境

```bash
cd /你的代码路径/data-selection-repro
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[data,viz]'
python -m pip install packaging psutil ninja sentencepiece
MAX_JOBS=4 python -m pip install 'flash-attn<3' --no-build-isolation
```

这里使用 CUDA 12.8 的 PyTorch wheel；服务器采用其他 CUDA 环境时，只需按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应 wheel。FlashAttention 的安装方式和编译依赖见[官方说明](https://github.com/Dao-AILab/flash-attention#installation-and-features)。不需要安装原目录的 macOS `requirements.lock`。

## 2. 设置目录、登录模型账户

```bash
export PCU_HOME=/data/pcu-select
export HF_HOME="$PCU_HOME/huggingface"
export WD="$PCU_HOME/runs/e1-001"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PCU_HOME"

hf auth login
docker pull python:3.11-slim
```

Hugging Face 账户需要有 `meta-llama/Llama-2-7b-hf` 的下载权限；登录方式见[官方 CLI 说明](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-auth-login)。模型和原始数据由运行入口自动下载，无需先手工准备模型清单。

如果服务器还没有 Docker，先由管理员按 [Docker 安装说明](https://docs.docker.com/engine/install/ubuntu/)安装并给当前账户使用权限，再执行上面的镜像下载。

## 3. 准备数据并完成邻居审查

```bash
bash scripts/run_main_e1.sh data
```

随后按[语义邻居审查流程](../scripts/experiments/README.md#2-数据准备)导出并裁决 top-20
邻居，必要时剔除和同分层回填，再记录 `reviewed_clean`。有未决项时先完成裁决。

## 4. 执行计算阶段

```bash
bash scripts/run_main_e1.sh offline
bash scripts/run_main_e1.sh less
bash scripts/run_main_e1.sh train
bash scripts/run_main_e1.sh report
```

这些入口先做就绪检查，训练使用 `--paper-protocol --semantic-review-policy adjudicated`。
长期运行可在 tmux 或服务器作业中依次执行。`all` 按 data/offline/less/train/report
顺序调用；已有干净数据快照时可用，新快照会在审查完成前停止。

全部底层 Python 命令直接写在 [run_main_e1.sh](../scripts/run_main_e1.sh) 中，可按需要单独执行。新终端先 `source .venv/bin/activate`，并重新设置第 2 节的环境变量。

脚本使用 5 个 seen PEFT、GSM8K/HumanEval/MMLU/TyDiQA 四个任务、Random/RDS+/Influence/LESS/PCU 五种方法、种子 0/1/2 和 10% 数据预算，共 **300 次目标训练**。每次训练 1000 步，每卡 batch 16、8 卡、梯度累积 1（global batch 128），使用 bfloat16、FlashAttention-2 和梯度检查点。离线阶段和 LESS 使用 `cuda:0`，目标训练内部启动 8 卡 DDP，直接使用 `python`，不再套 `torchrun`。

自动去重与文本去污染后，语义邻居必须全部裁决才可开始离线计算和训练。成本账本记录各阶段实际分配的设备数量；单卡离线时间不能直接替代论文全阶段八卡口径。

E1 不自动跳过已经完成的训练；不要把同一次 `train` 重复追加到同一结果文件。完整重跑时改用新的 `WD`（例如 `e1-002`），再执行 offline/less/train/report；数据可共用。

## 5. 结果位置

```text
$PCU_HOME/data/seven-sources-v2/   候选池、任务 sketch 和评估集
$WD/results/E1.jsonl              主实验逐条件结果
$WD/reports/E1/                   总表、逐任务和逐 PEFT 汇总
$WD/figures/                      E1 图表
$WD/targets/                      适配器、逐例预测和评估输出
$WD/cost/                         成本记录与汇总
```

E2–E5 和附录实验保留在[详细实验指引](../scripts/experiments/README.md)中，不包含在这次主实验启动脚本里。
