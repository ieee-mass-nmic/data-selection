#!/usr/bin/env bash
# Usage: [RUN_PROFILE=paper] [DRY_RUN=1] bash scripts/run_main_e1.sh [all|data|offline|less|train|report]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PCU_HOME="${PCU_HOME:-$HOME/pcu-select-work}"
export HF_HOME="${HF_HOME:-$PCU_HOME/huggingface}"
export TOKENIZERS_PARALLELISM=false
RUN_PROFILE="${RUN_PROFILE:-flexible}"
case "$RUN_PROFILE" in
    flexible)
        CONFIG="${CONFIG:-configs/pipeline/first_work.json}"
        DEFAULT_WORLD_SIZE=1; DEFAULT_SEEDS=0; DEFAULT_BATCH=1
        DEFAULT_ATTN=sdpa; DEFAULT_REVIEW=0; DEFAULT_FEATURE_BATCH=8 ;;
    paper)
        CONFIG="${CONFIG:-configs/pipeline/paper.json}"
        DEFAULT_WORLD_SIZE=8; DEFAULT_SEEDS="0 1 2"
        DEFAULT_BATCH=16; DEFAULT_ATTN=flash_attention_2; DEFAULT_REVIEW=1
        DEFAULT_FEATURE_BATCH=64 ;;
    *) echo "RUN_PROFILE must be flexible or paper" >&2; exit 2 ;;
esac
# Respect scheduler/user GPU visibility; world size alone selects the number of workers.
DATA="${DATA:-$PCU_HOME/data/seven-sources-v2}"
WD="${WD:-$PCU_HOME/runs/e1-001}"
MODEL="${MODEL:-meta-llama/Llama-2-7b-hf}"
SEMANTIC_MODEL="${SEMANTIC_MODEL:-sentence-transformers/all-mpnet-base-v2}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bfloat16}"
TARGET_WORLD_SIZE="${TARGET_WORLD_SIZE:-$DEFAULT_WORLD_SIZE}"
TARGET_BATCH_SIZE="${TARGET_BATCH_SIZE:-$DEFAULT_BATCH}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_STEPS="${MAX_STEPS:-1000}"
MAX_LEN="${MAX_LEN:-1024}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-$DEFAULT_ATTN}"
REQUIRE_SEMANTIC_REVIEW="${REQUIRE_SEMANTIC_REVIEW:-$DEFAULT_REVIEW}"
SEMANTIC_REVIEW_POLICY="${SEMANTIC_REVIEW_POLICY:-adjudicated}"
read -r -a TASK_LIST <<< "${TASKS:-gsm8k humaneval mmlu tydiqa}"
read -r -a PEFT_LIST <<< "${PEFTS:-L-r8-qv L-r16-qkvo L-r8-mlp IA3-attnmlp AD-b64}"
read -r -a METHOD_LIST <<< "${METHODS:-random rds_plus grad_sim less pcu}"
read -r -a SEED_LIST <<< "${SEEDS:-$DEFAULT_SEEDS}"
read -r -a BUDGET_LIST <<< "${BUDGETS:-0.10}"
DATA_ARGS=(--no-strict-paper --no-require-semantic-review)
PROTOCOL_ARGS=()
REPORT_ARGS=(--allow-partial)
if [[ "$RUN_PROFILE" == paper ]]; then
    DATA_ARGS=(--strict-paper --require-semantic-review)
    PROTOCOL_ARGS=(--paper-protocol)
    REPORT_ARGS=()
fi
case "$REQUIRE_SEMANTIC_REVIEW" in
    1) DATA_ARGS+=(--require-semantic-review) ;;
    0) DATA_ARGS+=(--no-require-semantic-review) ;;
    *) echo "REQUIRE_SEMANTIC_REVIEW must be 0 or 1" >&2; exit 2 ;;
esac
TRAIN_ARGS=()
if [[ -n "${EVAL_CAP:-}" ]]; then TRAIN_ARGS+=(--eval-cap "$EVAL_CAP"); fi
if [[ "${GRADIENT_CHECKPOINTING:-1}" == 1 ]]; then TRAIN_ARGS+=(--gradient-checkpointing); fi
if [[ "${DRY_RUN:-0}" != 1 ]]; then mkdir -p "$PCU_HOME" "$WD"; fi

run() {
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

has_method() {
    local item
    for item in "${METHOD_LIST[@]}"; do [[ "$item" != "$1" ]] || return 0; done
    return 1
}

prepare_data() {
    run python scripts/run_pipeline.py --config "$CONFIG" --data-dir "$DATA" \
        "${DATA_ARGS[@]}" --semantic-review-policy "$SEMANTIC_REVIEW_POLICY" --prepare-only
}

check_data() {
    run python scripts/paper/check_data_readiness.py --config "$CONFIG" --data-dir "$DATA" \
        "${DATA_ARGS[@]}" --semantic-review-policy "$SEMANTIC_REVIEW_POLICY" \
        --output "$WD/data-readiness.json"
}

offline() {
    check_data
    run python scripts/experiments/dump_peft_registry.py --model "$MODEL" --out-dir "$WD/registry"
    run python scripts/build_features.py --pool "$DATA/pool.jsonl" --workdir "$WD" \
        --selector "$MODEL" --semantic-model "$SEMANTIC_MODEL" \
        --device "$DEVICE" --dtype "$DTYPE" --max-len "$MAX_LEN" \
        --feature-batch-size "${FEATURE_BATCH_SIZE:-$DEFAULT_FEATURE_BATCH}"
    local task peft
    local sketches=() peft_configs=()
    for task in "${TASK_LIST[@]}"; do
        run python scripts/encode_task.py --sketch-file "$DATA/task/sketches/${task}_0.json" \
            --task-name "$task" --workdir "$WD"
        sketches+=("$WD/task/sketches/${task}_0.json")
    done
    for peft in "${PEFT_LIST[@]}"; do peft_configs+=("$WD"/registry/*/"${peft}.yaml"); done
    run python scripts/compute_lo_fidelity.py --workdir "$WD" \
        --peft-configs "${peft_configs[@]}" --task-sketches "${sketches[@]}"
    if has_method pcu; then
        run python scripts/build_hi_fidelity.py --workdir "$WD" --pool "$DATA/pool.jsonl" \
            --model "$MODEL" --device "$DEVICE" --pefts "${PEFT_LIST[@]}" --tasks "${TASK_LIST[@]}" \
            --q-hi-total "${Q_HI_TOTAL:-10000}" --q-hi-eval "${Q_HI_EVAL:-200}"
        run python scripts/train_scorer.py --workdir "$WD" --device "$DEVICE"
    fi
}

less() {
    check_data
    run python scripts/experiments/build_influence.py --method less --workdir "$WD" \
        --pool "$DATA/pool.jsonl" --model "$MODEL" --device "$DEVICE" --dtype "$DTYPE" \
        --max-len "$MAX_LEN" --pefts "${PEFT_LIST[@]}" --tasks "${TASK_LIST[@]}" \
        --warmup-steps "${LESS_WARMUP_STEPS:-200}" \
        --batch-size "${LESS_BATCH_SIZE:-$TARGET_BATCH_SIZE}" --d-proj 256
}

train() {
    check_data
    run python scripts/experiments/run_e1.py \
        --workdir "$WD" --pool "$DATA/pool.jsonl" --eval-dir "$DATA/eval" \
        --model "$MODEL" --device "$DEVICE" --tasks "${TASK_LIST[@]}" --pefts "${PEFT_LIST[@]}" \
        --methods "${METHOD_LIST[@]}" --budgets "${BUDGET_LIST[@]}" --seeds "${SEED_LIST[@]}" \
        --selection-seed 0 --sketch-seed 0 --max-steps "$MAX_STEPS" --max-len "$MAX_LEN" \
        --target-batch-size "$TARGET_BATCH_SIZE" --target-world-size "$TARGET_WORLD_SIZE" \
        --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" --dtype "$DTYPE" \
        --attn-implementation "$ATTN_IMPLEMENTATION" --length-bucketing \
        --code-samples "${CODE_SAMPLES:-20}" --code-temperature "${CODE_TEMPERATURE:-0.2}" \
        ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"} ${PROTOCOL_ARGS[@]+"${PROTOCOL_ARGS[@]}"} --semantic-review-policy "$SEMANTIC_REVIEW_POLICY"
}

report() {
    run python scripts/experiments/report_supplementary.py --results "$WD/results/E1.jsonl" \
        --out-dir "$WD/reports/E1" ${REPORT_ARGS[@]+"${REPORT_ARGS[@]}"}
    run python scripts/report_costs.py --workdir "$WD"
    run python scripts/plots/plot_e1.py --results "$WD/results/E1.jsonl" \
        --out-dir "$WD/figures" ${REPORT_ARGS[@]+"${REPORT_ARGS[@]}"}
}

case "${1:-all}" in
    all) prepare_data; offline; if has_method less; then less; fi; train; report ;;
    data) prepare_data ;;
    offline) offline ;;
    less) less ;;
    train) train ;;
    report) report ;;
    *) echo "Usage: bash scripts/run_main_e1.sh [all|data|offline|less|train|report]" >&2; exit 2 ;;
esac
