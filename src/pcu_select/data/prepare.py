"""Normalize raw task exports without discarding evaluation metadata."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal


def normalize_record(record: dict, task: str) -> dict:
    meta = dict(record.get("meta", {}))
    native_id = record.get("id", record.get("task_id"))
    if native_id is not None:
        meta["native_id"] = str(native_id)
    language = record.get("language")
    if task == "tydiqa" and not language:
        language = str(meta.get("native_id", "")).split("-", 1)[0] or None
    if "instruction" in record and "response" in record:
        return {**record, "meta": meta, "language": language}
    if task == "gsm8k":
        instruction, response = record["question"], record["answer"]
    elif task == "mmlu":
        choices = record["choices"]
        if len(choices) != 4:
            raise ValueError("MMLU expects four choices")
        instruction = record["question"] + "\n" + "\n".join(
            f"{label}. {choice}" for label, choice in zip("ABCD", choices)) + "\nAnswer:"
        answer = record["answer"]
        response = "ABCD"[answer] if isinstance(answer, int) else str(answer).strip()
        if response not in list("ABCD"):
            raise ValueError("invalid MMLU answer")
        meta["choices"] = choices
    elif task == "tydiqa":
        answers = record["answers"]
        answers = answers["text"] if isinstance(answers, dict) else answers
        answers = [answer["text"] if isinstance(answer, dict) else answer for answer in answers]
        if not answers or not all(isinstance(x, str) for x in answers):
            raise ValueError("TyDiQA requires nonempty text answers (GoldP schema)")
        context = record.get("context", record.get("passage_text"))
        question = record.get("question", record.get("question_text"))
        if not isinstance(context, str) or not isinstance(question, str):
            raise ValueError("TyDiQA requires context/question or passage_text/question_text")
        instruction = context + "\nQuestion: " + question + "\nAnswer:"
        response = answers[0]
        meta["answers"] = answers
    elif task == "humaneval":
        instruction, response = record["prompt"], record["canonical_solution"]
        meta.update({k: record[k] for k in ("test", "entry_point")})
    elif task == "pool":
        instruction = record["instruction"]
        if record.get("input"):
            instruction += "\n" + record["input"]
        response = record["output"]
    else:
        raise ValueError(f"unsupported raw task schema: {task}")
    return {"instruction": instruction, "response": response, "meta": meta,
            "source": record.get("source"), "language": language}


def prepare_jsonl(source: Path, destination: Path, task: str, *,
                  identity: Literal["content", "record"] = "content") -> Path:
    from pcu_select.data import JsonlPool

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".jsonl.tmp")
    try:
        with source.open(encoding="utf-8") as stream, temp.open("w", encoding="utf-8") as output:
            for line in stream:
                if line.strip():
                    row = normalize_record(json.loads(line), task)
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        JsonlPool.from_jsonl(temp, identity=identity)  # validate before publication
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    return destination
