"""Re-execute saved HumanEval completions against a supplied evaluation split."""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import zip_longest
import json
from pathlib import Path
import time

from pcu_select.eval.code_execution import (
    execute_humaneval_result, humaneval_program, inspect_code_image,
)
from pcu_select.types import Sample


def evaluate_completions(samples: list[Sample], predictions: Path, output_dir: Path, *,
                         image: str = "python:3.11-slim", timeout: float = 10.,
                         expected_completions: int = 20) -> dict:
    """Recompute pass@1 from container outcomes, retaining failures and raw logs."""
    if not samples or expected_completions < 1:
        raise ValueError("evaluation requires samples and positive completion count")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "predictions.jsonl"
    summary = output_dir / "evaluation.json"
    if output.exists() or summary.exists():
        raise ValueError("use a new output directory for re-executed completions")
    report: dict = {"status": "running", "task": "humaneval", "metric_name": "pass@1",
              "started_at": datetime.now(timezone.utc).isoformat(),
              "input_predictions": str(predictions.resolve()), "examples_expected": len(samples),
              "examples_completed": 0, "completions_executed": 0, "passed_completions": 0,
              "code_execution": "not_started", "passed_source": "container_exit_status"}
    started = time.perf_counter()
    try:
        runtime = inspect_code_image(image)
        report["runtime"] = runtime
        with predictions.open() as source, output.open("x") as target:
            for sample, line in zip_longest(samples, source):
                if sample is None or line is None:
                    raise ValueError("prediction/evaluation row counts differ")
                row = json.loads(line)
                if row.get("sample_id") != sample.sample_id or row.get("prompt") != sample.instruction:
                    raise ValueError("completion sample or prompt differs from the evaluation split")
                texts = row.get("completions", [])
                if len(texts) != expected_completions or not all(isinstance(text, str) for text in texts):
                    raise ValueError("stored completion count differs from the requested evaluation")
                if row.get("temperature") != .2:
                    raise ValueError("HumanEval completion records must use temperature=0.2")
                result = {"sample_id": sample.sample_id, "prompt": sample.instruction,
                          "test": sample.meta["test"], "entry_point": sample.meta["entry_point"],
                          "completions": texts, "n": len(texts), "temperature": row["temperature"],
                          "runtime": runtime, "execution_results": [], "passed": [],
                          "status": "incomplete", "score": None}
                # Execution changes pass outcomes, not the original model's
                # response likelihoods. Carry forward only measurements supplied
                # by the source record; code execution cannot infer a loss.
                for name in ("response_token_probability", "response_lm_loss",
                             "response_token_log_probs", "response_token_ids",
                             "response_token_count", "loss_source", "loss_token_scope"):
                    if name in row:
                        result[name] = row[name]
                try:
                    for completion in texts:
                        program = humaneval_program(sample.instruction, completion,
                                                    sample.meta["test"], sample.meta["entry_point"])
                        execution = execute_humaneval_result(program, image=runtime["image_id"],
                                                            timeout=timeout)
                        result["execution_results"].append(execution)
                        if execution["status"] == "runtime_error":
                            raise RuntimeError("HumanEval Docker runtime failed: " + execution["stderr"])
                        result["passed"].append(execution["passed"])
                        report["code_execution"] = "executed"
                        report["completions_executed"] += 1
                        report["passed_completions"] += int(execution["passed"])
                    result.update(status="complete", score=sum(result["passed"]) / len(texts))
                    report["examples_completed"] += 1
                finally:
                    target.write(json.dumps(result, ensure_ascii=False) + "\n")
                    target.flush()
        report.update(status="complete", metric=100 * report["passed_completions"] /
                      report["completions_executed"])
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(finished_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_sec=time.perf_counter() - started)
        summary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report
