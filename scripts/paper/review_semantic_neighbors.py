"""Build pair-level screening decisions and an explicit queue for semantic adjudication."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from pcu_select.data.audit import semantic_pair_evidence


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def satisfies(rule, evidence):
    predicates = rule.get("all", [])
    if not predicates:
        return False
    for condition in predicates:
        if condition["field"] not in evidence or condition["op"] not in {"<", "<=", ">", ">=", "=="}:
            raise ValueError("screening rule refers to an unsupported evidence field or comparison")
        value = evidence[condition["field"]]
        expected = condition["value"]
        operations = {"<": lambda: value < expected, "<=": lambda: value <= expected,
                      ">": lambda: value > expected, ">=": lambda: value >= expected,
                      "==": lambda: value == expected}
        if not operations[condition["op"]]():
            return False
    return True


def validate_protocol(protocol):
    if (not isinstance(protocol, dict) or protocol.get("schema_version") != 1
            or not isinstance(protocol.get("id"), str) or not protocol["id"].strip()
            or protocol.get("kind") != "machine_screen_and_ai_review"):
        raise ValueError("pair screening requires a named, versioned machine/AI review protocol")
    rules = protocol.get("machine_rules", {})
    if not isinstance(rules, dict) or protocol.get("fallback_rule") not in rules:
        raise ValueError("screening requires an explicit retained fallback rule")
    for rule in rules.values():
        if (not isinstance(rule, dict) or rule.get("decision") not in {"clear", "overlap", "unresolved"}
                or not isinstance(rule.get("reason"), str) or not rule["reason"].strip()
                or not isinstance(rule.get("all"), list) or not rule["all"]):
            raise ValueError("every screening rule requires a decision, reason and nonempty predicates")
        for condition in rule["all"]:
            if (not isinstance(condition, dict) or not isinstance(condition.get("field"), str)
                    or condition.get("op") not in {"<", "<=", ">", ">=", "=="}
                    or not isinstance(condition.get("value"), (int, float, bool))
                    or not math.isfinite(condition["value"])):
                raise ValueError("screening rule predicate is invalid")
    if rules[protocol["fallback_rule"]]["decision"] != "unresolved":
        raise ValueError("the retained fallback must require adjudication for unmatched inputs")


def decide(item, neighbor, protocol, adjudications):
    evidence = semantic_pair_evidence(item, neighbor)
    key = evidence["input_sha256"]
    pair = {"sample_id": neighbor["sample_id"], "pair_sha256": key, "evidence": evidence}
    if key in adjudications:
        judgment = adjudications[key]
        if (judgment.get("decision") not in {"clear", "overlap", "unresolved"}
                or not isinstance(judgment.get("reason"), str) or not judgment["reason"].strip()):
            raise ValueError("AI judgments need an explicit decision and its reason")
        if judgment["decision"] == "clear" and (evidence["prompt_exact"] or evidence["candidate_contains_eval_prompt"]):
            raise ValueError("AI clearance cannot override an exact or embedded benchmark prompt")
        if judgment.get("sample_id", neighbor["sample_id"]) != neighbor["sample_id"]:
            raise ValueError("AI judgment refers to a different candidate")
        pair.update(method="ai_review", decision=judgment["decision"], reason=judgment["reason"])
        return pair
    for rule_id, rule in protocol["machine_rules"].items():
        if rule_id == protocol["fallback_rule"]:
            continue
        if satisfies(rule, evidence):
            if rule["decision"] == "clear" and (evidence["prompt_exact"] or evidence["candidate_contains_eval_prompt"]):
                raise ValueError("a screening rule cannot clear an exact or embedded benchmark prompt")
            pair.update(method="machine_screen", decision=rule["decision"],
                        rule_id=rule_id, reason=rule["reason"])
            return pair
    fallback = protocol["machine_rules"][protocol["fallback_rule"]]
    if fallback["decision"] != "unresolved" or not satisfies(fallback, evidence):
        raise ValueError("the retained fallback must require adjudication for unmatched inputs")
    pair.update(method="machine_screen", decision="unresolved", rule_id=protocol["fallback_rule"],
                reason=fallback["reason"])
    return pair


def _build_staged(data_dir, protocol_path, output_dir, final_output_dir, *, adjudication_paths=(),
                  reviewer="Codex assistant", model="GPT-6"):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    audit_dir = data_dir / "audit"
    metadata = json.loads((audit_dir / "semantic_audit.json").read_text())
    neighbors_path = audit_dir / "semantic_neighbors.jsonl"
    if digest(neighbors_path) != metadata["audit_sha256"]:
        raise ValueError("semantic audit changed before screening")
    protocol_bytes = Path(protocol_path).read_bytes()
    protocol = json.loads(protocol_bytes)
    validate_protocol(protocol)
    if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(model, str) or not model.strip():
        raise ValueError("screening requires an identified reviewer and AI model")
    adjudications = {}
    for path in adjudication_paths:
        with Path(path).open() as stream:
            for line in stream:
                if line.strip():
                    value = json.loads(line)
                    key = value["pair_sha256"]
                    if key in adjudications and adjudications[key] != value:
                        raise ValueError("conflicting judgments for the same pair")
                    adjudications[key] = value
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol_target = output_dir / "review_protocol.json"
    decisions, counts, exclusions, seen_judgments = [], Counter(), set(), set()
    max_cosine, task_counts = {}, Counter()
    pending = output_dir / "pending_pairs.jsonl"
    with neighbors_path.open() as source, pending.open("w") as queue:
        for line in source:
            item = json.loads(line)
            pairs = [decide(item, neighbor, protocol, adjudications) for neighbor in item["neighbors"]]
            for neighbor, pair in zip(item["neighbors"], pairs):
                counts[item["task"], pair["method"], pair["decision"]] += 1
                if pair["pair_sha256"] in adjudications:
                    seen_judgments.add(pair["pair_sha256"])
                if pair["decision"] in {"overlap", "unresolved"}:
                    exclusions.add(pair["sample_id"])
                if pair["decision"] == "unresolved":
                    queue.write(json.dumps({"task": item["task"], "eval_id": item["eval_id"],
                        "instruction": item["instruction"], "response": item["response"],
                        "neighbor": neighbor, **pair}, ensure_ascii=False) + "\n")
            decisions.append({"task": item["task"], "eval_id": item["eval_id"],
                "overlap_candidate_ids": [p["sample_id"] for p in pairs if p["decision"] == "overlap"],
                "pair_decisions": pairs})
            task_counts[item["task"]] += 1
            max_cosine[item["task"]] = max(max_cosine.get(item["task"], -1), item["neighbors"][0]["cosine"])
    if seen_judgments != set(adjudications):
        raise ValueError("some judgments do not refer to this exact audit")
    protocol_target.write_bytes(protocol_bytes)
    review = {"schema_version": 2, "audit_sha256": metadata["audit_sha256"],
              "encoder_sha256": metadata["encoder_sha256"], "reviewer": reviewer,
              "review_method": {"kind": protocol["kind"], "protocol": protocol["id"],
                  "protocol_file": "review_protocol.json", "protocol_sha256": digest(protocol_target),
                  "model": model}, "decisions": decisions}
    review_path = output_dir / "semantic_review.json"
    review_path.write_text(json.dumps(review, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {"items": len(decisions), "pairs": sum(counts.values()), "items_by_task": dict(task_counts),
              "counts": [{"task": key[0], "method": key[1], "decision": key[2], "pairs": n}
                         for key, n in sorted(counts.items())],
              "candidates_requiring_action": len(exclusions), "candidate_exclusion_ids": sorted(exclusions),
              "max_cosine": max_cosine, "review_file": str(final_output_dir / review_path.name),
              "review_sha256": digest(review_path), "pending_file": str(final_output_dir / pending.name),
              "pending_sha256": digest(pending), "audit_sha256": metadata["audit_sha256"]}
    (output_dir / "screening_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def build(data_dir, protocol_path, output_dir, *, adjudication_paths=(), reviewer="Codex assistant",
          model="GPT-6"):
    """Stage all outputs before publication; failed input validation leaves prior files untouched."""
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".semantic-review-", dir=output_dir) as temporary:
        stage = Path(temporary)
        report = _build_staged(data_dir, protocol_path, stage, output_dir,
                              adjudication_paths=adjudication_paths, reviewer=reviewer, model=model)
        for name in ("pending_pairs.jsonl", "semantic_review.json", "screening_summary.json"):
            os.replace(stage / name, output_dir / name)
        # Commit the protocol after all review outputs are ready. Interrupted commits
        # remain hash-inconsistent and cannot pass the semantic evidence validator.
        protocol_target = data_dir / "audit/review_protocol.json"
        protocol_temporary = protocol_target.with_suffix(".json.pending")
        protocol_temporary.write_bytes((stage / "review_protocol.json").read_bytes())
        os.replace(protocol_temporary, protocol_target)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adjudications", type=Path, action="append", default=[])
    parser.add_argument("--reviewer", default="Codex assistant")
    parser.add_argument("--model", default="GPT-6")
    args = parser.parse_args()
    report = build(args.data_dir, args.protocol, args.output_dir, adjudication_paths=args.adjudications,
                   reviewer=args.reviewer, model=args.model)
    print(json.dumps({k: v for k, v in report.items() if k != "candidate_exclusion_ids"}, indent=2))


if __name__ == "__main__":
    main()
