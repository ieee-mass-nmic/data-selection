#!/usr/bin/env bash
# Usage: bash scripts/run_main_e1.sh [all|data|offline|less|train|report]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PCU_HOME="${PCU_HOME:-$HOME/pcu-select-work}"
export HF_HOME="${HF_HOME:-$PCU_HOME/huggingface}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
DATA="$PCU_HOME/data/seven-sources-v2"
WD="${WD:-$PCU_HOME/runs/e1-001}"
MODEL="${MODEL:-meta-llama/Llama-2-7b-hf}"
SEMANTIC_MODEL="${SEMANTIC_MODEL:-sentence-transformers/all-mpnet-base-v2}"
TASKS=(gsm8k humaneval mmlu tydiqa)
PEFTS=(L-r8-qv L-r16-qkvo L-r8-mlp IA3-attnmlp AD-b64)
mkdir -p "$PCU_HOME" "$WD"

prepare_data() {
    python scripts/run_pipeline.py \
        --config configs/pipeline/first_work.json --prepare-only
}

check_data() {
    python scripts/paper/check_data_readiness.py \
        --config configs/pipeline/first_work.json \
        --semantic-review-policy adjudicated \
        --output "$WD/data-readiness.json"
}

offline() {
    check_data
    python scripts/experiments/dump_peft_registry.py \
        --model "$MODEL" --out-dir "$WD/registry"
    python scripts/build_features.py \
        --pool "$DATA/pool.jsonl" --workdir "$WD" \
        --selector "$MODEL" --semantic-model "$SEMANTIC_MODEL" \
        --device cuda:0 --dtype bfloat16 --max-len 1024
    for task in "${TASKS[@]}"; do
        python scripts/encode_task.py \
            --sketch-file "$DATA/task/sketches/${task}_0.json" \
            --task-name "$task" --workdir "$WD"
    done
    python scripts/compute_lo_fidelity.py \
        --workdir "$WD" \
        --peft-configs "$WD"/registry/seen/*.yaml \
        --task-sketches "$WD"/task/sketches/*_0.json
    python scripts/build_hi_fidelity.py \
        --workdir "$WD" --pool "$DATA/pool.jsonl" \
        --model "$MODEL" --device cuda:0 \
        --pefts "${PEFTS[@]}" --tasks "${TASKS[@]}" \
        --q-hi-total 10000 --q-hi-eval 200
    python scripts/train_scorer.py --workdir "$WD" --device cuda:0
}

less() {
    check_data
    python scripts/experiments/build_influence.py \
        --method less --workdir "$WD" --pool "$DATA/pool.jsonl" \
        --model "$MODEL" --device cuda:0 \
        --pefts "${PEFTS[@]}" --tasks "${TASKS[@]}" \
        --warmup-steps 200 --checkpoint-steps 50 100 150 200 \
        --batch-size 16 --d-proj 256
}

train() {
    check_data
    python scripts/experiments/run_e1.py \
        --workdir "$WD" --pool "$DATA/pool.jsonl" --eval-dir "$DATA/eval" \
        --model "$MODEL" --device cuda:0 \
        --tasks "${TASKS[@]}" --pefts "${PEFTS[@]}" \
        --methods random rds_plus grad_sim less pcu \
        --budgets 0.10 --seeds 0 1 2 --selection-seed 0 --sketch-seed 0 \
        --max-steps 1000 --max-len 1024 \
        --target-batch-size 16 --target-world-size 8 \
        --gradient-accumulation-steps 1 --dtype bfloat16 \
        --gradient-checkpointing --attn-implementation flash_attention_2 \
        --length-bucketing --code-samples 20 --code-temperature 0.2 \
        --paper-protocol --semantic-review-policy adjudicated
}

report() {
    python scripts/experiments/report_supplementary.py \
        --results "$WD/results/E1.jsonl" --out-dir "$WD/reports/E1"
    python scripts/report_costs.py --workdir "$WD"
    python scripts/plots/plot_e1.py \
        --results "$WD/results/E1.jsonl" --out-dir "$WD/figures"
}

case "${1:-all}" in
    all) prepare_data; offline; less; train; report ;;
    data) prepare_data ;;
    offline) offline ;;
    less) less ;;
    train) train ;;
    report) report ;;
    *) echo "Usage: bash scripts/run_main_e1.sh [all|data|offline|less|train|report]" >&2; exit 2 ;;
esac
