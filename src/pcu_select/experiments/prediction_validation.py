"""Read-only metric recomputation for stored per-example evaluation records."""
from __future__ import annotations

from itertools import zip_longest
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pcu_select.data.provenance import sha256_file
from pcu_select.eval.task_metrics import (
    numeric_answer, token_f1, tydiqa_language, tydiqa_language_scores, tydiqa_macro_f1,
)

TASK_SIZE = {"gsm8k": 1319, "humaneval": 164, "mmlu": 14042, "tydiqa": 5077}
METRIC_NAMES = {"gsm8k": "exact_match", "humaneval": "pass@1", "mmlu": "accuracy", "tydiqa": "f1"}


def prediction_row(task: str, sample, prediction: str) -> dict:
    """Score a supplied prediction against its reference without generating text."""
    if task == "gsm8k":
        answer = numeric_answer(prediction)
        score = float(answer is not None and answer == numeric_answer(sample.response))
    elif task == "mmlu":
        score = float(prediction == sample.response.strip())
    elif task == "tydiqa":
        score = max(token_f1(prediction, ref) for ref in sample.meta.get("answers", [sample.response]))
    else:
        raise ValueError(task)
    row = {"sample_id": sample.sample_id, "prediction": prediction,
           "reference": sample.response, "score": score}
    if task == "tydiqa":
        row.update(language=tydiqa_language(sample), native_id=sample.meta.get("native_id"),
                   references=sample.meta.get("answers", [sample.response]))
    if task != "mmlu":
        row["prompt"] = (sample.instruction.rstrip() + "\nLet's think step by step.\n"
                         if task == "gsm8k" else sample.instruction)
    return row


def verify_predictions(task: str, samples: list, path: Path) -> dict:
    """Recompute scores; HumanEval flags are checked arithmetically, not executed."""
    if task not in METRIC_NAMES or not samples:
        raise ValueError("verification requires a known task and nonempty evaluation samples")
    scores, losses = [], []
    passed_total = 0
    completion_count = 0
    execution_records = 0
    loss_sources: Counter[str] = Counter()
    response_tokens = 0
    with path.open() as stream:
        for sample, line in zip_longest(samples, stream):
            if sample is None or line is None:
                raise ValueError("prediction/evaluation row counts differ")
            row = json.loads(line)
            if row["sample_id"] != sample.sample_id:
                raise ValueError("prediction sample identity/order differs")
            if task == "humaneval":
                flags = row["passed"]
                draws = row["n"]
                if (type(draws) is not int or draws < 1 or len(flags) != draws
                        or len(row["completions"]) != draws or row["temperature"] <= 0
                        or not all(isinstance(p, bool) for p in flags)
                        or not all(isinstance(text, str) for text in row["completions"])):
                    raise ValueError("HumanEval completion contract differs")
                if "execution_results" in row:
                    executions = row["execution_results"]
                    if (len(executions) != draws or any(result.get("passed") != passed
                            or result.get("status") not in {"passed", "failed", "timeout"}
                            for result, passed in zip(executions, flags))):
                        raise ValueError("HumanEval execution results differ from pass flags")
                    execution_records += draws
                score = float(np.mean(flags))
                passed_total += sum(flags)
                completion_count += draws
            else:
                if row["reference"] != sample.response:
                    raise ValueError("reference answer differs")
                if task == "mmlu" and "option_log_likelihoods" in row:
                    options = row["option_log_likelihoods"]
                    if set(options) != set("ABCD") or not np.isfinite(list(options.values())).all():
                        raise ValueError("invalid MMLU option log likelihoods")
                    prediction = "ABCD"[int(np.argmax([options[choice] for choice in "ABCD"]))]
                    if prediction != row["prediction"]:
                        raise ValueError("MMLU prediction differs from option log likelihoods")
                score = prediction_row(task, sample, row["prediction"])["score"]
            if not np.isfinite(row["score"]) or abs(score - row["score"]) > 1e-14:
                raise ValueError("stored per-example score differs from recomputation")
            expected_prompt = (sample.instruction.rstrip() + "\nLet's think step by step.\n"
                               if task == "gsm8k" else sample.instruction)
            if task != "mmlu" and row["prompt"] != expected_prompt:
                raise ValueError("prompt differs")
            scores.append(score)
            # Completion execution can produce task scores without a model
            # forward on reference responses. Keep missing loss distinct from zero.
            if not any(name in row for name in (
                    "response_token_probability", "response_lm_loss", "response_token_log_probs")):
                continue
            if not all(name in row for name in ("response_token_probability", "response_lm_loss")):
                raise ValueError("incomplete response probability/loss record")
            probability, loss = row["response_token_probability"], row["response_lm_loss"]
            if not 0 <= probability <= 1 or not np.isfinite(loss) or loss < 0:
                raise ValueError("invalid response probability/loss")
            if "response_token_log_probs" in row:
                log_probs = np.asarray(row["response_token_log_probs"], dtype=float)
                count = row["response_token_count"]
                if (log_probs.ndim != 1 or count != len(log_probs)
                        or len(row["response_token_ids"]) != count
                        or not np.isfinite(log_probs).all() or np.any(log_probs > 0)):
                    raise ValueError("invalid response token likelihoods")
                reconstructed = -float(log_probs.mean()) if count else 0.0
                if abs(reconstructed - loss) > 1e-6:
                    raise ValueError("response loss does not match token log probabilities")
                if not np.isclose(probability, np.exp(-loss), rtol=1e-6, atol=0):
                    raise ValueError("response probability does not match measured likelihoods")
                response_tokens += count
            elif probability <= 0 or abs(-np.log(probability) - loss) > 1e-14:
                raise ValueError("response loss does not match token probability")
            loss_sources[row.get("loss_source", "recorded_scalar")] += 1
            losses.append(loss)
    aggregate = tydiqa_macro_f1(samples, scores) if task == "tydiqa" else float(np.mean(scores))
    result = {"examples": len(scores), "metric_name": METRIC_NAMES[task],
              "metric": 100 * aggregate,
              "eval_loss": float(np.mean(losses)) if len(losses) == len(scores) else None,
              "loss_examples": len(losses), "missing_loss_examples": len(scores) - len(losses),
              "predictions_sha256": sha256_file(path), "loss_sources": dict(loss_sources),
              "response_tokens": response_tokens}
    if task == "tydiqa":
        result.update(metric_protocol="tydiqa_goldp_squad11_non_english_macro",
            language_f1={language: 100 * value for language, value in tydiqa_language_scores(samples, scores).items()})
    if task == "humaneval":
        result.update(completions=completion_count, passed_completions=passed_total,
                      code_execution="not_verified", passed_source=("recorded_container_results"
                          if execution_records == completion_count else "recorded_flags"),
                      execution_records=execution_records)
    return result
