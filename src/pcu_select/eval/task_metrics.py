"""Repository-owned downstream protocols (scores in [0, 100]).

GSM8K: greedy numeric exact match; MMLU: conditional likelihood of A/B/C/D;
TyDiQA-GoldP: SQuAD 1.1 token F1, macro-averaged over non-English languages;
HumanEval: sampled pass@1.
HumanEval executes generated code only in a restricted, disposable Docker container.
These explicit protocols are not a claim of equivalence to every leaderboard recipe.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import json
import re
import string
from typing import Any

import numpy as np
import torch

from pcu_select.features.tokenization import encode_response_lm
from pcu_select.types import ValidationSketch
from pcu_select.eval.code_execution import (
    execute_humaneval as execute_humaneval,
    execute_humaneval_result,
    humaneval_program,
    inspect_code_image,
)


def numeric_answer(text: str) -> Decimal | None:
    text = text.rsplit("####", 1)[-1].replace(",", "")
    values = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    try:
        return Decimal(values[-1]) if values else None
    except InvalidOperation:
        return None


def answer_tokens(text: str) -> list[str]:
    """SQuAD 1.1 normalization used by the official TyDiQA-GoldP evaluator."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def token_f1(prediction: str, reference: str) -> float:
    pred, truth = answer_tokens(prediction), answer_tokens(reference)
    common = sum((Counter(pred) & Counter(truth)).values())
    return 2 * common / (len(pred) + len(truth)) if common else 0.0


TYDIQA_LANGUAGES = {"arabic", "bengali", "english", "finnish", "indonesian",
                   "korean", "russian", "swahili", "telugu"}


def tydiqa_language(sample) -> str:
    language = sample.language or str(sample.meta.get("native_id", "")).split("-", 1)[0]
    if language not in TYDIQA_LANGUAGES:
        raise ValueError(f"TyDiQA-GoldP requires a valid language: {sample.sample_id}")
    return language


def tydiqa_language_scores(samples, scores) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for sample, score in zip(samples, scores):
        grouped.setdefault(tydiqa_language(sample), []).append(float(score))
    if not set(grouped) - {"english"}:
        raise ValueError("TyDiQA-GoldP requires non-English evaluation examples")
    return {language: float(np.mean(values)) for language, values in sorted(grouped.items())}


def tydiqa_macro_f1(samples, scores) -> float:
    per_language = tydiqa_language_scores(samples, scores)
    return float(np.mean([value for language, value in per_language.items() if language != "english"]))


@dataclass
class BuiltinTaskMetric:
    task_name: str
    eval_set: ValidationSketch
    max_new_tokens: int = 256
    max_len: int = 1024
    code_image: str = "python:3.11-slim"
    code_timeout: float = 10.0
    code_samples: int = 20
    code_temperature: float = 0.2
    predictions: list[dict] = field(default_factory=list)
    code_runtime: dict = field(default_factory=dict)

    @property
    def metric_name(self) -> str:
        return {"gsm8k": "exact_match", "mmlu": "accuracy", "tydiqa": "f1",
                "humaneval": "pass@1"}[self.task_name]

    def validate(self) -> None:
        if self.task_name not in ("gsm8k", "mmlu", "tydiqa", "humaneval"):
            raise ValueError(f"no builtin metric for {self.task_name}; supply a metric factory")
        if not self.eval_set.samples or self.max_new_tokens <= 0 or self.max_len < 2:
            raise ValueError("evaluation requires samples and a positive generation budget")
        for sample in self.eval_set.samples:
            if self.task_name == "gsm8k" and numeric_answer(sample.response) is None:
                raise ValueError(f"GSM8K reference has no numeric answer: {sample.sample_id}")
            if self.task_name == "mmlu" and sample.response.strip() not in list("ABCD"):
                raise ValueError("MMLU response must be one of A/B/C/D; use prepare_data.py")
            if self.task_name == "tydiqa":
                refs = sample.meta.get("answers", [sample.response])
                if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or not r.strip() for r in refs):
                    raise ValueError("TyDiQA requires a nonempty list of reference answers")
                tydiqa_language(sample)
            if self.task_name == "humaneval" and not all(
                sample.meta.get(k) for k in ("test", "entry_point")
            ):
                raise ValueError("HumanEval requires meta.test and meta.entry_point")
        if self.task_name == "humaneval":
            if self.code_samples < 1 or self.code_temperature <= 0:
                raise ValueError("HumanEval requires positive code_samples and code_temperature")
            self.code_runtime = inspect_code_image(self.code_image)

    @torch.no_grad()
    def __call__(self, model: Any, tokenizer: Any) -> tuple[str, float]:
        self.predictions = []
        self.code_runtime = {}
        self.validate()
        model.eval()
        device = next(model.parameters()).device
        scores = []
        for sample in self.eval_set.samples:
            if self.task_name == "mmlu":
                likelihoods = []
                for choice in "ABCD":
                    enc = encode_response_lm(tokenizer, sample.instruction, choice, max_len=self.max_len)
                    ids = torch.tensor([enc["input_ids"]], device=device)
                    logits = model(input_ids=ids).logits[0, -ids.shape[1]:][:-1].float().log_softmax(-1)
                    mask = torch.tensor(enc["response_mask"][1:], device=device).bool()
                    # Compare the label itself, not EOS likelihood.
                    if ids[0, -1].item() == tokenizer.eos_token_id:
                        mask[-1] = False
                    if not mask.any():
                        raise ValueError("MMLU answer has no scored tokens")
                    ll = logits.gather(1, ids[0, 1:, None]).squeeze(1)[mask].sum()
                    likelihoods.append(float(ll))
                prediction = "ABCD"[int(np.argmax(likelihoods))]
                score = float(prediction == sample.response.strip())
            else:
                # The paper specifies greedy chain-of-thought but does not pin
                # its literal template. Keep this explicit and persist it below.
                prompt = (sample.instruction.rstrip() + "\nLet's think step by step.\n"
                          if self.task_name == "gsm8k" else sample.instruction)
                tokens = tokenizer(prompt, add_special_tokens=True)["input_ids"]
                context = int(getattr(model.config, "max_position_embeddings", self.max_len + self.max_new_tokens))
                keep = min(self.max_len, context - self.max_new_tokens)
                if keep <= 0:
                    raise ValueError("generation budget exceeds model context window")
                ids = torch.tensor([tokens[-keep:]], device=device)
                completions: list[str] = []
                passed: list[bool] = []
                executions: list[dict] = []
                draws = self.code_samples if self.task_name == "humaneval" else 1
                if self.task_name == "humaneval":
                    record = {"sample_id": sample.sample_id, "prompt": prompt,
                        "completions": completions, "passed": passed, "execution_results": executions,
                        "test": sample.meta["test"], "entry_point": sample.meta["entry_point"],
                        "runtime": dict(self.code_runtime), "n": 0, "expected_completions": draws,
                        "temperature": self.code_temperature, "status": "incomplete", "score": None}
                    self.predictions.append(record)
                for _ in range(draws):
                    sampling = ({"do_sample": True, "temperature": self.code_temperature,
                                 "top_p": 1.0, "top_k": 0}
                                if self.task_name == "humaneval" else {"do_sample": False})
                    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=self.max_new_tokens, **sampling,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                    prediction = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
                    completions.append(prediction)
                    if self.task_name == "humaneval":
                        code = humaneval_program(prompt, prediction, sample.meta["test"],
                                                 sample.meta["entry_point"])
                        execution = execute_humaneval_result(code, image=self.code_runtime["image_id"],
                                                            timeout=self.code_timeout)
                        executions.append(execution)
                        record["n"] = len(completions)
                        if execution["status"] == "runtime_error":
                            raise RuntimeError("HumanEval Docker runtime failed: " + execution["stderr"])
                        passed.append(execution["passed"])
                if self.task_name == "gsm8k":
                    answer = numeric_answer(prediction)
                    score = float(answer is not None and answer == numeric_answer(sample.response))
                elif self.task_name == "tydiqa":
                    references = sample.meta.get("answers", [sample.response])
                    score = max(token_f1(prediction, ref) for ref in references)
                else:
                    score = float(np.mean(passed))  # unbiased pass@1 = c / n
                    record.update(status="complete", score=score)
                    scores.append(score)
                    continue
            scores.append(score)
            self.predictions.append({"sample_id": sample.sample_id, "prediction": prediction,
                                     "reference": sample.response, "score": score})
            if self.task_name == "mmlu":
                self.predictions[-1]["option_log_likelihoods"] = dict(zip("ABCD", likelihoods))
            else:
                self.predictions[-1]["prompt"] = prompt
            if self.task_name == "tydiqa":
                self.predictions[-1].update(language=tydiqa_language(sample),
                    native_id=sample.meta.get("native_id"), references=sample.meta.get("answers", [sample.response]))
        aggregate = (tydiqa_macro_f1(self.eval_set.samples, scores)
                     if self.task_name == "tydiqa" else float(np.mean(scores)))
        return self.metric_name, 100.0 * aggregate

    def save_predictions(self, path) -> None:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.predictions))


def build_task_metric(*, task_name: str, eval_set: ValidationSketch, args=None, **_) -> BuiltinTaskMetric:
    metric = BuiltinTaskMetric(task_name, eval_set,
        max_new_tokens=getattr(args, "max_new_tokens", 256),
        max_len=getattr(args, "max_len", 1024),
        code_image=getattr(args, "code_image", "python:3.11-slim"),
        code_samples=getattr(args, "code_samples", 20),
        code_temperature=getattr(args, "code_temperature", 0.2))
    metric.validate()
    return metric
