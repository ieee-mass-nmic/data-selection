# 论文与附录实验运行指引

依赖和快速启动见根 [README](../../README.md)。以下命令从仓库根目录执行，使用 Bash。模型、数据、缓存与实验输出统一放在项目外的数据目录。实验结果由模型训练与评估生成；汇总入口读取各次运行的 JSONL、Parquet 和成本账本。

协议依据为 `paper/Sections/04_method.tex`、`05_experiments.tex` 和 `08_appendix.tex`。新实验请使用全新工作目录，并保持特征、标签、scorer、校准头及结果的数据版本和容量协议一致。本目录不包含历史快照或实验结果；所有标签、权重、选数和成绩须重新生成。

普通运行默认单卡、种子 0，可自由设置 `--seeds`、`--target-world-size`、`--target-batch-size`、`--gradient-accumulation-steps`、`--max-steps`、`--eval-cap` 及各实验的任务/配置列表，不启用 `--paper-protocol` 即不会校验论文固定资源配方。便捷入口见[单卡启动](../../docs/gpu_quickstart.md)。下文保留完整论文矩阵作为可选参考。

部分实验已完成时，`report_supplementary.py --allow-partial` 和 `plot_e1.py --allow-partial` 可立即汇总，缺失数量写入 `coverage.json`。单种子的标准差留空，基线差值仅基于实际匹配的种子。

## 1. 环境与公共变量

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,viz,data]'
export PCU_HOME="$HOME/.cache/pcu-select-repro"
export HF_HOME="$PCU_HOME/huggingface"
export TOKENIZERS_PARALLELISM=false
DATA="$PCU_HOME/data/seven-sources-v2"
WD="$PCU_HOME/runs/paper"
PIPELINE_CONFIG="${PIPELINE_CONFIG:-configs/pipeline/paper.json}"
MODEL="${MODEL:-meta-llama/Llama-2-7b-hf}"
SEMANTIC_MODEL="${SEMANTIC_MODEL:-sentence-transformers/all-mpnet-base-v2}"
REVIEW="$PCU_HOME/reviews/seven-sources-v2"
mkdir -p "$DATA" "$WD"
```

在云服务器可把 `PCU_HOME` 指向大容量数据盘。访问 Llama-2 时使用有模型权限的 Hugging Face 账户执行 `hf auth login`。`MODEL` 也可直接设为本地检查点目录。模型默认通过 Hugging Face 缓存下载到 `HF_HOME`。

论文参考配方使用 8 张 H20-96GB、bfloat16 和 FlashAttention-2。运行前在对应 CUDA/PyTorch 环境安装 `flash-attn`；严格入口会要求启用该注意力实现，不自动回退。小规模测试可以使用单卡或 CPU，但不能当作论文硬件计时结果。

HumanEval 通过隔离 Docker 容器执行生成代码：

```bash
docker pull python:3.11-slim
```

评估使用 20 个 temperature=0.2 的采样 completion，以 `c/20` 计算每题 Pass@1。容器关闭网络、禁用宿主目录挂载并限制执行时间和资源。GSM8K 使用 greedy numeric exact match，MMLU 比较 A/B/C/D 的条件对数似然，TyDiQA-GoldP 使用 greedy 答案、SQuAD 1.1 归一化和多参考 token F1，先按语言平均，再对非英语语言宏平均；指标单位均为百分比。

GSM8K 固定在问题后追加 `\nLet's think step by step.\n` 以明确执行 CoT，逐例预测保存实际 prompt。论文没有给出 CoT 的逐字模板，因此这一约定需要与历史实验模板核对；不能据此声称已复现历史分数。

## 2. 数据准备

当前完整流水线使用真实七源新协议：

```bash
python scripts/run_pipeline.py --config "$PIPELINE_CONFIG" --prepare-only
DATA="$PCU_HOME/data/seven-sources-v2"
```

同一配置直接运行 `scripts/run_pipeline.py --workdir ...` 会先构建或验证此数据快照，
自动接入 pool、四任务评估集和 sketch，随后进行离线学习、选数、微调和评估。
来源清单为 `configs/data/seven_sources.hf.json`，固定完整 commit 和文件名。
FLAN 使用固定 revision 下全部 14 个发布分区、2,157 个分片，
按完整发布范围内的 eligible rows 计算任务分层比例；抽样和回填均保持这些比例。
配额为 FLAN/OpenOrca/Tulu/OASST1/CodeAlpaca/Dolly/WizardLM =
130k/85k/50k/5k/15k/10k/5k，总计 300k；调整理由见清单和根 README。
过滤和去重后的空缺仅从同一来源、同一 stratum 补齐；分层不足时终止构建。
provenance 保留原分层目标、最终计数、来源 ID 和回填链。
`first_work.json` 已启用严格构建，并绑定四任务 train/eval 的官方 dataset、完整 revision、split 与文件。
分片范围与完整 revision 一起固定，构建过程使用磁盘索引并保留原始来源 ID。
生成的新快照与论文历史快照是否完全相同，仍需原始快照核对。

默认配置设置 `data.require_semantic_review=true` 和
`data.semantic_review_policy=adjudicated`，完整训练前必须完成下述全量邻居裁决。
严格论文入口仅接受 `reviewed_clean`，不接受未决项或确认重叠。
`--prepare-only` 完成自动去污染后保持 pending，供复核使用。
构建和已有快照校验均排除完整 sketch 提示，包括包装与 few-shot 中的嵌入题目；
不足 13 词的通用题干只做完整提示相等检查。
修改清单或本地输入会使现有快照校验失败，需设置新的输出目录重建。
已确认的语义重叠必须剔除并重新准备依赖产物；`screened` 通过仅表示完成筛查，不能写成所有语义重叠均已排除。

可独立扫描该快照，报告包含候选 ID、sketch ID、行号及输入哈希；
存在重叠时退出码为 1：

```bash
python scripts/check_sketch_overlap.py --data-dir "$DATA" \
  --output "$PCU_HOME/reviews/sketch_overlap.json"
```

以下本地导出示例用于非严格自定义实验：

七个候选源、分层字段和源配额见 `configs/data/paper_sources.example.json`。按该模板设置本地原始导出或 Hugging Face 来源。模板中的本地输入路径使用环境变量 `PCU_EXPORTS`，将其指向原始导出目录，再运行：

```bash
export PCU_EXPORTS="$PCU_HOME/exports"
python scripts/prepare_paper_data.py \
  --manifest configs/data/paper_sources.example.json --output-dir "$DATA" \
  --allow-protocol-overrides
```

准备后的布局：

```text
data/
  pool.jsonl
  train/{gsm8k,humaneval,mmlu,tydiqa}.jsonl
  task/sketches/{gsm8k,humaneval,mmlu,tydiqa}_0.json
  provenance.json
  eval/{gsm8k,humaneval,mmlu,tydiqa}.jsonl
```

规范化记录包含 `instruction`、`response`，可附 `source`、`language` 和 `meta`。HumanEval 评估保留 `meta.test` 与 `meta.entry_point`，TyDiQA 保留 `meta.answers`。HumanEval 的任务 sketch 来自 MBPP 与 CodeAlpaca，各 16 条；任务 sketch、候选池和评估集按论文过滤规则构造。

准备入口默认核验七源完整 revision、最终配额、seed=0、四任务官方来源和每任务 32 条 sketch；本地导出及自定义数据必须显式传 `--allow-protocol-overrides`，偏差写入 provenance。数据源在过滤后不足时会报错，不降低阈值或跨来源补齐。

自动去污染后，还需完成逐测试样本 top-20 语义邻居筛查。编码器固定为
`sentence-transformers/all-mpnet-base-v2`，保留模型提交、文件指纹、归一化向量和
实际计算精度。以下命令使用同一版本及共享的内容缓存：

```bash
python scripts/audit_paper_data.py --data-dir "$DATA" --device cuda:0 \
  --model-revision e8c3b32edf5434bc2275fc9bab85f82640a19130 \
  --batch-size 64 --chunk-size 8192 \
  --cache-dir "${PCU_HOME:-$HOME/.cache/pcu-select-repro}/data/semantic-cache"
python scripts/paper/review_semantic_neighbors.py --data-dir "$DATA" \
  --protocol configs/data/semantic_review.json --output-dir "$REVIEW"
```

筛查器对每个样本对保存命中的规则、文本哈希和相似度证据；未命中清除规则的对进入
`pending_pairs.jsonl`。`screened` 策略保留这些对作未决诊断；`adjudicated` 策略要求
实际阅读疑似对后提供逐对判断，或保守剔除对应候选。
人工和 AI 判断须如实区分；AI 判断文件每行含 `pair_sha256`、`sample_id`、
`decision`（`clear`、`overlap` 或 `unresolved`）和具体 `reason`。
将判断文件通过 `--adjudications <文件>` 传给筛查器重新生成复核记录。
不能把空重叠列表或低余弦值单独当作完成复核的证据。

```bash
python scripts/audit_paper_data.py --data-dir "$DATA" \
  --review "$REVIEW/semantic_review.json"
```

记录器独立核验全部 20,602 个测试样本及其 412,040 个邻居对、实际输入文本、
模型和向量指纹、规则证据及每对结论。有未决项时状态保持 `review_incomplete`。
发现重叠或选择保守排除时，将候选 ID 写入 JSON 列表，在新目录按原来源和原分层补齐：

```bash
NEXT_DATA="${DATA}-clean-001"
python scripts/paper/replace_pool_snapshot.py refill --source "$DATA" \
  --destination "$NEXT_DATA" --manifest "$DATA/protocol_manifest.json" \
  --excluded-ids "$REVIEW/excluded_ids.json"
```

补录后，将 `DATA` 切换到 `NEXT_DATA`，并在新的流水线配置中将 `data.output_dir` 改为该目录、`data.manifest` 改为该目录下的 `protocol_manifest.json`；再让 `PIPELINE_CONFIG` 指向新配置。重新设定独立的 `REVIEW` 和 `WD`，重新运行上面的语义审查及就绪检查，再开始离线学习。否则完整流水线仍会读取旧数据配置。

补录保留原构建历史和修订链，并重新执行评估集、sketch 与池内去重；新池必须重新导出
邻居并筛查，缓存只复用同一模型下 ID 和文本均未改变的向量。仅非严格诊断可用 `screened` 接受
精确 pool/eval 快照的 `review_incomplete` 或 `reviewed_clean` 状态，前者的未决项
仍需如实保留；`adjudicated` 只接受 `reviewed_clean`。两种策略均核验完整邻居覆盖和
逐对依据，且拒绝已确认的重叠。结果不保证检出所有跨语言或语义改写；模型的
512-token 截断限制也保存在指纹中。

单独转换原始任务 JSONL：

```bash
python scripts/prepare_data.py --task gsm8k \
  --input "$DATA/raw/gsm8k_train.jsonl" --output "$DATA/train/gsm8k.jsonl"
```

| `--task` | 原始字段 |
|---|---|
| pool | instruction、output，可附 input |
| gsm8k | question、answer |
| mmlu | question、四个 choices、answer（0–3 或 A–D） |
| tydiqa | context、question、answers.text |
| humaneval | prompt、canonical_solution、test、entry_point |

## 3. 公共离线阶段

逐项入口在 `launches/<调用ID>/` 保存启动参数、源码包与 `outcome.json`。
共享工作目录中的每次调用独立留存；结果行的 `extra.launch` 关联相应启动清单。
PEFT 配置包含实际 backbone 形状及容量协议版本，修改前的条件编码不能与新标签混用。

先物化完整 17 配置注册表，再构建特征、任务 sketch 和两种监督标签。特征与任务编码使用同一个 backbone、语义编码器、投影维度和种子；任务编码及后续阶段自动继承 `offline_config.json`。

```bash
python scripts/experiments/dump_peft_registry.py --model "$MODEL" \
  --out-dir "$WD/registry"
python scripts/build_features.py --pool "$DATA/pool.jsonl" --workdir "$WD" \
  --selector "$MODEL" --device cuda:0 --dtype bfloat16 --max-len 1024 \
  --semantic-model "$SEMANTIC_MODEL"
for T in gsm8k humaneval mmlu tydiqa; do
  python scripts/encode_task.py --sketch-file "$DATA/task/sketches/${T}_0.json" \
    --task-name "$T" --workdir "$WD" --sketch-size 32 --sketch-seed 0
done
python scripts/compute_lo_fidelity.py --workdir "$WD" \
  --peft-configs "$WD"/registry/seen/*.yaml \
  --task-sketches "$WD"/task/sketches/*.json
python scripts/build_hi_fidelity.py --workdir "$WD" --pool "$DATA/pool.jsonl" \
  --model "$MODEL" --tasks gsm8k humaneval mmlu tydiqa --device cuda:0 \
  --q-hi-total 10000 --q-hi-eval 200
python scripts/train_scorer.py --workdir "$WD" --device cuda:0
```

高保真标签执行 coverage/uncertainty/boundary 的 50%/30%/20% 三阶段采样，两 anchor（base、200 步 warm LoRA）与两个 horizon（1、4）共同构成离线监督。`labels/hi_eval.parquet` 独立用于排序评估。`scorer/ckpt_b.pt` 是应用入口。Phase B 从训练标签中按条件留出两个 PEFT 与一个任务，选择验证 NDCG@100 最佳的 epoch；分割与训练历史分别保存在 `scorer/validation_split.json`、`scorer/training_history.json`。用 `--val-peft-count` 和 `--val-task-count` 显式调整留出数量。

每次短更新使用目标样本及 7 条不重复填充样本，并在同一 triple 的 anchor/horizon 间固定该 batch。原始标签保留 filler IDs。proxy 在各 `(PEFT, task)` 内归一化秩；短更新按 `(PEFT, task, anchor, horizon)` 归一化后按 0.4/0.6 聚合。梯度缓存采用 bfloat16 位存储的 memory map，读取时分块解码为 float32。

论文未给出 boundary 邻域的精确函数；实现采用围绕 10% cutoff 的连续距离权重。填充样本在相同 PEFT/task 条件的候选池内，按 triple 和 seed 确定性抽取。

## 4. LESS 与公共目标训练设置

主文的 LESS 使用每个目标 PEFT 的 200 步 warmup、多 checkpoint Adam 预处理梯度、投影 datastore 和任务 sketch 查询。下面覆盖 E1、E4 与 E5 使用的全部配置：

```bash
python scripts/experiments/build_influence.py --method less \
  --workdir "$WD" --pool "$DATA/pool.jsonl" --model "$MODEL" --device cuda:0 \
  --tasks gsm8k humaneval mmlu tydiqa \
  --pefts L-r8-qv L-r16-qkvo L-r8-mlp IA3-attnmlp AD-b64 \
          L-r4-qv L-r32-qkvo L-r64-all L-r8-lowlayers L-r8-highlayers \
          AD-b16 AD-b256 PRE-l16 PT-l32 LN \
  --warmup-steps 200 --checkpoint-steps 50 100 150 200 \
  --batch-size 16 --d-proj 256

COMMON=(--workdir "$WD" --pool "$DATA/pool.jsonl" --eval-dir "$DATA/eval"
        --model "$MODEL" --device cuda:0 --budgets 0.10 --seeds 0 1 2
        --selection-seed 0 --sketch-seed 0 --max-steps 1000 --max-len 1024
        --target-batch-size 16 --target-world-size 8 --gradient-accumulation-steps 1
        --dtype bfloat16 --gradient-checkpointing
        --attn-implementation flash_attention_2 --length-bucketing --paper-protocol
        --semantic-review-policy adjudicated
        --code-samples 20 --code-temperature 0.2)
```

训练入口内部启动 8 个 DDP worker，从 `--device` 指定的 GPU 起分配设备；每卡 batch 16、累积 1 次，global batch 128。不要再用 torchrun 包裹此入口。`--max-steps` 是优化器更新次数；每个 epoch 重排全部所选样本并按长度组 batch。目标训练种子变化时，同一子集复用，选数随机种子保持 0。评估使用完整 eval split。`--paper-protocol` 检查训练设置、数据审计、300K pool、848 维样本特征、缓存精度和 32 条 sketch；调试运行去掉此标记并明确降低资源设置。

LESS datastore 按 PEFT 复用，新增任务只计算 sketch 查询。修改 datastore 构建参数时使用 `--rebuild-datastore`。`--method peft_grad` 提供单 checkpoint 普通 PEFT 参数梯度对照。外部 LESS 分数仍可通过 `import_less.py` 导入，输入须包含测量成本、来源版本、命令和校验信息。

## 5. 逐项实验

| 论文实验 | 入口 | 默认配置与输出 |
|---|---|---|
| 主对比、逐任务结果 | `run_e1.py` | 5 seen PEFT × 4 task × Random/RDS+/Influence/LESS/PCU；`results/E1.jsonl` |
| 摊销与新增 PEFT 成本 | `run_e2.py` | 实测离线、datastore、查询及选数成本；`E2.jsonl`、`E2_cost_model.json` |
| Reuse-one-LESS | `run_reuse_less.py` | 固定 source LESS 子集迁移到目标 PEFT；`REUSE_LESS.jsonl` |
| 组件消融 | `run_e3.py` | 2 task × 2 PEFT，条件/监督/不确定性/聚类配额消融；`E3.jsonl` |
| 配置敏感性、mismatch | `run_e4.py` | 7 LoRA 配置、子集重叠及完整迁移矩阵；`E4.jsonl`、`E4_overlap.json` |
| L0/L1/L2、Cal-200/500 | `run_e5.py` | 8 held-out 目标，含 LN、Prefix、P-Tuning；`E5.jsonl` |
| 动机：排序分歧与噪声基线 | `build_motivation_values.py` | anchor × seed 重复的 utility；`motivation/values.parquet` |
| 动机：跨 PEFT 迁移 | `run_motivation_transfer.py` | 4×4 source/target 矩阵；`MOT_F2.jsonl` |
| 独立排序与不确定性校准 | `evaluate_ranking.py` | 独立 hi_eval、排序指标及 10-bin reliability/ECE |
| 高保真标签预算 | `run_hf_budget.py` | 2500/5000/10000 标签，分别主动标注与重训 |
| 候选池规模与在线计时 | `run_pool_scaling.py` | 50K/100K/300K/1M，分别特征提取和在线计时 |

### 主对比、成本与固定子集复用

```bash
python scripts/experiments/run_e1.py "${COMMON[@]}"
python scripts/experiments/run_e2.py "${COMMON[@]}"
python scripts/experiments/run_reuse_less.py "${COMMON[@]}" --source-peft L-r8-qv
```

预算敏感性使用独立结果文件，避免与主表混合：

```bash
python scripts/experiments/run_e1.py "${COMMON[@]}" --budgets 0.05 0.10 0.30 \
  --results "$WD/results/E1_budgets.jsonl"
```

E2 与池规模实验共用在线外层计时：从请求验证开始，覆盖缓存读取、推理、CPU 聚类、
哈希与所有选数产物落盘。`cost/online_totals.jsonl` 保存端到端时间；主账本以
`apply_score`、`apply_select` 和 `apply_overhead` 分解该区间，不重复累计外层总数。
每条设备事件记录实际分配数量与 GPU 型号。现有离线和选数入口分配一张 GPU，
目标训练分配八张、评估一张；这些测量不可直接视作全阶段预留 8×H20 的论文成本。

### 未调优原模型

```bash
python scripts/evaluate_untuned.py \
  --model meta-llama/Llama-2-7b-hf \
  --model-revision "${MODEL_REVISION:?请先设置完整模型commit}" \
  --data-dir "$DATA" --seed 0 --device cuda:0 \
  --attn-implementation flash_attention_2 --output-dir "$WD/untuned"
```

模型和 tokenizer 使用同一完整 commit，不创建适配器；保存四任务逐例预测、
复算指标、数据哈希和启动记录。此入口与微调模型共用任务评估器。

### 组件消融与配置敏感性

```bash
for V in no_zp family_onehot no_zt no_activation lo_only hi_only; do
  python scripts/train_scorer.py --workdir "$WD" --variant "$V" --device cuda:0
done
python scripts/experiments/run_e3.py "${COMMON[@]}" --tasks gsm8k humaneval
python scripts/experiments/run_e4.py "${COMMON[@]}" --tasks gsm8k humaneval
```

E3 自动加载六个变体检查点，并执行 global top-k、uniform/adaptive quota、alpha 扫描和不确定性惩罚消融。`hi_only` 跳过 proxy 预训练和 proxy loss。其他变体如 `no_difficulty` 可先用 `train_scorer.py --variant no_difficulty` 训练，再通过 `--scorer-variants tag=path` 指定。该选项替换默认变体列表；需要同时评估六个默认变体时，将它们的 `tag=path` 一并列出。

E3 的主排序指标使用明确的最终策略顺序：选中样本在前，未选中样本在后，各组内按
`q = mu - lambda * sigma` 降序，平分按候选池顺序。NDCG 在独立 `hi_eval.parquet`
的已标注候选上截取该顺序计算，因此衡量完整选数策略。`scores.npz` 同时保存候选 ID、
`mu`、`sigma`、`q` 和最终序数分数；结果的 `ranking_diagnostics` 保留 mu/q 的独立排序指标。
E1 等默认 scorer 排序仍标注为 `scorer_mean`，不能把两类 NDCG 混在一起平均。
仅改变配额而不改变 scorer 的变体，mu 的 NDCG 应完全一致。该定义用于新运行，
不据此反推或填入论文 S9 的历史数值。

### 结构迁移与校准

```bash
python scripts/experiments/build_calib_labels.py --workdir "$WD" \
  --pool "$DATA/pool.jsonl" --model "$MODEL" --device cuda:0 \
  --tasks gsm8k humaneval mmlu --n-calib 500
python scripts/experiments/run_e5.py "${COMMON[@]}" --tasks gsm8k humaneval mmlu \
  --calib-labels "$WD/labels/calib.parquet" --calib-sizes 200 500
```

L0 为 L-r32-qkvo、AD-b16；L1 为 L-r64-all、AD-b256、L-r8-highlayers；L2 为 LN、PRE-l16、PT-l32。校准标签使用 warm anchor 与 horizon=1；冻结 scorer，仅拟合残差线性头。LN 只更新每个 block 的两个 RMSNorm scale，排除模型最后的 RMSNorm。Adapter 为每层一个 post-block residual bottleneck。

普通 `select_subset.py` 和完整流水线自动读取 scorer 同目录的 `support.json`，
根据实际训练支持执行分流。Seen 直接评分；只有对应 seen 参考配置存在时，
L-r32-qkvo 和 AD-b16 才作为 L0 零样本评分；其余同家族新配置按 L1 处理，
新家族按 L2 处理。Mahalanobis 距离仅作为诊断，不覆盖结构分层。
L1/L2 使用 `--calibration-ckpt` 指定的校准头，或默认读取工作目录中该
PEFT/task 的已校验 LESS 分数；外部 LESS 目录可用 `--fallback-workdir` 指定。
缺少这两类产物会停止，不会继续使用未校准分数。校准头必须绑定
`peft_id`、`task_id` 和 `scorer_sha256`；`run_e5.py` 新输出会保存这些字段。
旧 scorer 缺少 `support.json` 时需重新训练。
完整流水线默认训练与应用同一 `pefts` 列表；可用 `target_pefts` 指定应用目标，
`calibration_checkpoints[PEFT名称][任务名称]` 指定校准头，`fallback_workdir`
指定 LESS 产物根目录。每次选数保存 `routing.json`，结果行记录实际选择路径。
LESS 的已有构建成本保存于 `selection_prerequisite_costs`，不并入当前调用的
实测 wall-clock；比较独立部署总成本时必须同时计入这些前置成本。
E1/E2 等明确标记 `method=pcu` 的实验不接受隐式 LESS 分流，需显式运行对应基线。
E4-a/b/c 为共享 scorer 的配置敏感性实验，显式使用 `zero_shot` 支持策略，
所有配置均调用 scorer，保留 `pcu_zero_shot` 路由、原始结构分层与实际选数成本。
它不会请求校准或隐式改用 LESS，故默认七配置在选择阶段不依赖 LESS；
E4-b 中显式请求的 LESS 比较项仍需要先构建对应 baseline 产物。

Cal-200 从固定采样顺序取前 200 条原始增益，在这 200 条内重新归一化，避免借用 Cal-500 额外标签的排序信息。严格入口核验校准 sidecar 的 warm/horizon=1/batch=8 配置。自适应配额严格使用 `max(v, 0)`，非正簇零配额；正值簇容量不足时明确报错，不能靠平移分数改变论文算法。

### 动机实验与结构容量表

```bash
python scripts/experiments/build_table1.py --model "$MODEL" --from-model \
  --device cuda:0 --out-dir "$WD/tables/structure"
python scripts/experiments/build_influence.py --method peft_grad \
  --workdir "$WD" --pool "$DATA/pool.jsonl" --model "$MODEL" --device cuda:0 \
  --tasks gsm8k humaneval \
  --pefts L-r8-qv L-r16-qkvo L-r8-mlp L-r4-qv L-r32-qkvo \
          L-r8-lowlayers L-r8-highlayers IA3-attnmlp AD-b64
python scripts/experiments/build_motivation_values.py --workdir "$WD" \
  --pool "$DATA/pool.jsonl" --model "$MODEL" --device cuda:0 \
  --tasks gsm8k humaneval --n-val 2000 --seeds 0 1 \
  --pefts L-r8-qv L-r16-qkvo L-r8-mlp L-r4-qv L-r32-qkvo \
          L-r8-lowlayers L-r8-highlayers IA3-attnmlp AD-b64 \
  --warm-anchor "$WD/anchors/warm_lora.pt"
python scripts/experiments/run_motivation_transfer.py "${COMMON[@]}" \
  --tasks gsm8k humaneval --select-signal less
```

动机采样先按候选 ID 排序，再使用指定 seed 抽取，输出 `values.samples.txt` 与 `values.sampling.json` 记录精确样本顺序、采样算法和数量。跨运行回放时给 `build_motivation_values.py` 传 `--sample-ids <上次的values.samples.txt>` 并指定新的 `--out`；可省略 `--n-val`，显式指定时必须与 ID 数量一致。不会尝试拟合旧论文相关矩阵，也不再依赖原特征缓存的行顺序。

使用短更新 utility 做迁移探针：

```bash
python scripts/experiments/run_motivation_transfer.py "${COMMON[@]}" \
  --tasks gsm8k humaneval --select-signal u_hi \
  --values "$WD/motivation/values.parquet" --results "$WD/results/MOT_F2_uhi.jsonl"
```

该探针的所有 source 和 Random/RDS+ 对照使用同一组已标注候选样本。迁移图先对目标训练种子取均值，在每个任务内按目标列的 matched diagonal 归一化，再跨任务平均。

### 标签预算与候选池规模

```bash
python scripts/experiments/run_hf_budget.py "${COMMON[@]}" \
  --label-budgets 2500 5000 10000
SCALING_DATA="${PCU_HOME:-$HOME/.cache/pcu-select-repro}/data/seven-sources-1m-v2"
python scripts/experiments/run_pool_scaling.py --workdir "$WD" \
  --pool "$SCALING_DATA/pool.jsonl" --model "$MODEL" --device cuda:0 \
  --tasks gsm8k humaneval mmlu tydiqa --pefts L-r8-qv \
  --pool-sizes 50000 100000 300000 1000000 --repeats 3
```

每个标签预算使用独立的三阶段采样、标签与 scorer；每个候选池规模真实提取其特征，分别记录 scorer、聚类和端到端计时。上面的运行命令读取独立准备的本地池；本目录不包含 1M 原文或计时，需先用下面的准备命令重建规模池。输出分别位于 `sweeps/hf_budget/` 与 `sweeps/pool_scaling/`；可用 `--output-root` 指定新的 sweep 目录。

从固定公开版本重建规模池：

```bash
SCALING_DATA="${PCU_HOME:-$HOME/.cache/pcu-select-repro}/data/seven-sources-1m-v2"
python scripts/prepare_paper_data.py --manifest configs/data/pool_scaling.hf.json \
  --output-dir "$SCALING_DATA" --allow-protocol-overrides
```

重建后可将规模命令的 `--pool` 指向 `"$SCALING_DATA/pool.jsonl"`。

## 6. 汇总与绘图

目标训练目录的 `evaluation.json` 汇总本次评估；`predictions.jsonl` 保存生成结果、
逐例得分和响应似然，`response_likelihoods.jsonl` 保存同一模型的逐 token
对数概率。MMLU 记录四选项似然以便重新取 argmax。可直接重算一个目标目录：

```bash
TARGET="$WD/targets/gsm8k_L-r8-qv_b0.1_s0"
python scripts/recompute_metrics.py --task gsm8k --eval-data "$DATA/eval/gsm8k.jsonl" \
  --predictions "$TARGET/predictions.jsonl" --output "$TARGET/recomputed_metrics.json"
```

该命令重新计算任务指标和平均逐例损失。仅有 completion 的记录可以重算任务指标；
没有响应似然时损失为 `null`，报告同时列出损失覆盖数量。
HumanEval 的 pass 标志汇总与执行分开，重新执行已有 completion 使用：

```bash
TARGET="$WD/targets/humaneval_L-r8-qv_b0.1_s0"
python scripts/evaluate_completions.py --eval "$DATA/eval/humaneval.jsonl" \
  --predictions "$TARGET/predictions.jsonl" --output-dir "$WD/evaluation/humaneval" \
  --image python:3.11-slim --completions-per-item 20 --timeout 10
```

`--output-dir` 使用新的目录。
每个 completion 保留程序、镜像 ID、退出码、stdout/stderr 和耗时。
容器运行故障会终止评估并保留已执行记录，测试失败和超时则计入任务得分。
评估中断时已训练的适配器和部分输出仍会保留，`evaluation.json` 记录失败原因。

```bash
python scripts/experiments/evaluate_ranking.py --workdir "$WD" --device cuda:0 --plot
```

独立排序评估读取 `hi_eval.parquet`，输出 `results/ranking/` 下的逐条件排序指标、预测与 reliability 图表。
默认评估 Top-10%，每组 `k=max(1,ceil(0.1*n))` 且严格小于 `n`，
每个 PEFT/task 条件必须至少有两条独立评估记录；输出同时记录 `n`、`k` 和实际比例。
可用 `--top-fraction` 预先指定其他比例。使用绝对 `--k 100` 时每个条件必须有
超过 100 条记录，否则停止；不会把 K 截成整组大小后报告恒为 1 的命中率。
10-bin ECE 定义为各 bin 中 `|RMSE(u_hi−mu)−mean(sigma)|` 按样本占比加权之和，空 bin 权重为零。

```bash
for E in E1 E2 E4 E5 REUSE_LESS; do
  python scripts/experiments/report_supplementary.py \
    --results "$WD/results/$E.jsonl" --out-dir "$WD/reports/$E"
done
python scripts/experiments/report_supplementary.py \
  --results "$WD/results/E3.jsonl" --baseline "pcu_strat=adaptive" \
  --out-dir "$WD/reports/E3"
python scripts/experiments/report_supplementary.py \
  --results "$WD/results/MOT_F2.jsonl" --baseline transfer_random \
  --out-dir "$WD/reports/MOT_F2"
python scripts/experiments/report_supplementary.py \
  --results "$WD/sweeps/hf_budget/HF_BUDGET.jsonl" "$WD/results/E1.jsonl" \
  --hf-manifest "$WD/sweeps/hf_budget/manifest.json" --out-dir "$WD/reports/hf_budget"
python scripts/experiments/report_supplementary.py \
  --pool-timings "$WD/sweeps/pool_scaling/POOL_SCALING.jsonl" \
  --out-dir "$WD/reports/pool_scaling"
python scripts/report_costs.py --workdir "$WD"

python scripts/plots/plot_e1.py --results "$WD/results/E1.jsonl" --out-dir "$WD/figures"
python scripts/plots/plot_e2.py --results "$WD/results/E2.jsonl" \
  --cost-model "$WD/results/E2_cost_model.json" --out-dir "$WD/figures"
python scripts/plots/plot_e3.py --results "$WD/results/E3.jsonl" --out-dir "$WD/figures"
python scripts/plots/plot_e4.py --results "$WD/results/E4.jsonl" \
  --overlap "$WD/results/E4_overlap.json" --out-dir "$WD/figures"
python scripts/plots/plot_e4_report.py --results "$WD/results/E4.jsonl" \
  --overlap "$WD/results/E4_overlap.json" --out-dir "$WD/figures/report"
python scripts/plots/plot_e5.py --results "$WD/results/E5.jsonl" --out-dir "$WD/figures"
python scripts/plots/plot_motivation_f1.py --values "$WD/motivation/values.parquet" \
  --out-dir "$WD/figures"
python scripts/plots/plot_motivation_f2.py --results "$WD/results/MOT_F2.jsonl" \
  --out-dir "$WD/figures"
```

新运行的结果通过统一报告入口汇总：

```bash
python scripts/experiments/report_supplementary.py \
  --results "$WD/results/E1.jsonl" --out-dir "$WD/reports/paper_results"
```

该入口消费指定的实验产物，并把报告写入 `--out-dir`。新结果和图表保存在指定的外部工作目录，不使用旧 `result/` 归档。

E4、E5 和迁移绘图遇到多个预算或模型时，使用 `--budget`、`--model` 选择单个面板；E4 的预算还须与 `--overlap` 文件一致。E1 的预算曲线可直接读取 `E1_budgets.jsonl`。

报告输出按条件聚合的均值、种子 SD、逐任务和逐配置表、匹配 cell 的差值/胜率、cell bootstrap 与 task-grouped bootstrap 区间。HF 报告可用 `--baseline-per-peft-gpu-h` 与 `--pcu-per-peft-gpu-h` 输入同一任务集合的实测边际成本，计算 break-even。GPU-hours 按实际执行设备的同步墙钟时间计量，CPU 时间单独保存；成本表读取 `cost/accounting.jsonl`。

E2 成本模型 schema 3 仅计算选数成本，每个 `(PEFT, task)` 的子集跨实际训练种子只付一次选数费用；下游训练不进入 break-even/Pareto 成本轴。DDP 训练按实际分配卡数计量（论文参考为 8 卡），训练后单卡评估单独计量；离线阶段记录其实际使用的设备，不能将其他硬件或单卡测量冒充论文的 8×H20 实测值。种子 SD 使用样本标准差（ddof=1）。

`features/preparation_costs.json` 与 `task/preparation_costs_<task_id>.json` 分开记录 semantic、gradient、overhead。RDS+ 仅承担 semantic 和公共缓存开销，Influence 承担 gradient 和公共缓存开销；后者包含共享 forward 的难度/激活统计，元数据明确标为保守上界。组件明细不再次叠加到总账。完整 scorer 的固定成本排除消融训练；重复构建或失败的离线记录会要求使用干净工作目录。

E5 校准模式成本包含基础 scorer、所购标签、残差头拟合和聚类；账本仍保留实际增量开销。校准 sidecar 将逐标签测量绑定到 Parquet 哈希，非逐标签的剩余开销按标签数分摊并注明；缺少实测成本不能当作零。Reuse-one-LESS 只付一次 source datastore，但保留所有不同任务的查询成本。

## 7. 小规模启动与自动验证

```bash
OMP_NUM_THREADS=1 python scripts/smoke_pipeline.py --workdir "$PCU_HOME/runs/smoke"
OMP_NUM_THREADS=1 python -m pytest -q
python -m ruff check src tests scripts
python -m mypy
```

使用新的 smoke 目录名重复执行。下面从上述 smoke 产物启动 E1 的 Random、RDS+ 和 PCU，包含真实目标训练和评估：

```bash
SMOKE="$PCU_HOME/runs/smoke"
mkdir -p "$SMOKE/eval"
cp "$SMOKE/data/gsm8k_eval.jsonl" "$SMOKE/eval/gsm8k.jsonl"
OMP_NUM_THREADS=1 python scripts/experiments/run_e1.py \
  --workdir "$SMOKE" --pool "$SMOKE/data/pool.jsonl" \
  --eval-dir "$SMOKE/eval" --model "${SMOKE}_fixtures/llama" \
  --tasks gsm8k --pefts L-r8-qv IA3-attnmlp --methods random rds_plus pcu \
  --device cpu --dtype float32 --budgets 0.25 --seeds 0 \
  --max-steps 1 --target-batch-size 2 --gradient-accumulation-steps 1 \
  --max-len 64 --max-new-tokens 4
```

其他实验使用相同的本地模型、pool、eval 目录及训练限制；按所需配置先构建 LESS、校准标签或变体 scorer。按小池规模设置 `--n-val`；`--n-calib`、`--calib-sizes` 与标签预算须不超过相应候选或三元组数量。`--selection-only` 可单独检查选数与排序阶段。

## 汇总完整性

`report_supplementary.py` 与质量图表入口共用完整性检查，从结果关联的 `launch.json` 读取预先声明的实验矩阵，
核对 manifest SHA 后拒绝缺失、多余、重复单元及非有限指标。比较方法在相同种子上
先作差，再汇总到 PEFT/task 条件。报告目录中的 `expected_grid.json` 保存核对用矩阵。
只绘制 E2 成本图时可给 `plot_e2.py` 加 `--cost-only`，仍核验完整单元矩阵，允许没有下游成绩。
无启动记录的外部结果须显式传 `--expected-grid <JSON文件>`；文件为单元列表，
每项包含 `method`、`peft`、`task`、`budget`、`seed`、`model`、`label_budget`、`source_peft`。
该计划应在收集成绩前确定，不能从剩余成功记录反推。

动机图的相关性按每格有效任务数平均；常数向量的未定义相关性保留为缺失。
输出同时包含矩阵和有效任务数 CSV，便于检查图与统计汇总是否一致。
