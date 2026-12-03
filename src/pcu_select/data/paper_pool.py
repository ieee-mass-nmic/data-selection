"""Build the paper's seven-source pool and disjoint task sketches from exports."""
from __future__ import annotations

import ast
from array import array
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import gzip
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import unicodedata

import numpy as np

from pcu_select.data.prepare import normalize_record
from pcu_select.data.provenance import input_fingerprints, sha256_file
from pcu_select.data.sketch import save_sketch
from pcu_select.types import Sample, ValidationSketch
from pcu_select.utils.seeding import sample_id_of, stable_hash

PAPER_SOURCES = {
    "flan": ("Open-Orca/FLAN", "6845b1b3", 130000),
    "openorca": ("Open-Orca/OpenOrca", "aaeb6859", 85000),
    "tulu": ("allenai/tulu-v2-sft-mixture", "0bc269ee", 50000),
    "oasst1": ("OpenAssistant/oasst1", "fdf72ae0", 5000),
    "codealpaca": ("sahil2801/CodeAlpaca-20k", "152bb5e9", 15000),
    "dolly": ("databricks/databricks-dolly-15k", "bdd27f4d", 10000),
    "wizardlm": ("WizardLMTeam/WizardLM_evol_instruct_70k", "16b48bd8", 5000),
}

PAPER_TASKS = {"gsm8k", "humaneval", "mmlu", "tydiqa"}

# Independent upstream contracts; changing an input manifest cannot redefine them.
PAPER_SOURCE_REVISIONS = {'flan': '6845b1b3b53c6d5c5b1e49767ed759df3fc246cc',
 'openorca': 'aaeb685926c8fcd0931ff94535ce6de3a94ca105',
 'tulu': '0bc269ee0506b425634c9f2141a44377eef89e77',
 'oasst1': 'fdf72ae0827c1cda404aff25b6603abec9e3399b',
 'codealpaca': '152bb5e9a29651266b018106053980070a0521a1',
 'dolly': 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
 'wizardlm': '16b48bd8eecad79d4f42e1ab641db317e1b27443'}
PAPER_TASK_INPUTS = {'gsm8k': {'train': {'path': 'openai/gsm8k',
                     'revision': '740312add88f781978c0658806c59bc2815b9866',
                     'split': 'train',
                     'files': ['main/train-00000-of-00001.parquet']},
           'eval': {'path': 'openai/gsm8k',
                    'revision': '740312add88f781978c0658806c59bc2815b9866',
                    'split': 'test',
                    'files': ['main/test-00000-of-00001.parquet']}},
 'mmlu': {'train': {'path': 'cais/mmlu',
                    'revision': 'c30699e8356da336a370243923dbaf21066bb9fe',
                    'split': 'dev',
                    'files': ['all/dev-00000-of-00001.parquet']},
          'eval': {'path': 'cais/mmlu',
                   'revision': 'c30699e8356da336a370243923dbaf21066bb9fe',
                   'split': 'test',
                   'files': ['all/test-00000-of-00001.parquet']}},
 'humaneval': {'eval': {'path': 'openai/openai_humaneval',
                        'revision': '7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544',
                        'split': 'test',
                        'files': ['openai_humaneval/test-00000-of-00001.parquet']}},
 'tydiqa': {'train': {'path': 'google-research-datasets/tydiqa',
                      'revision': 'da78f23f9119363459acbaf46bf89426ff26c259',
                      'config': 'secondary_task',
                      'split': 'train',
                      'files': ['secondary_task/train-00000-of-00001.parquet']},
            'eval': {'path': 'google-research-datasets/tydiqa',
                     'revision': 'da78f23f9119363459acbaf46bf89426ff26c259',
                     'config': 'secondary_task',
                     'split': 'validation',
                     'files': ['secondary_task/validation-00000-of-00001.parquet']}},
 'mbpp': {'train': {'path': 'google-research-datasets/mbpp',
                    'revision': '4bb6404fdc6cacfda99d4ac4205087b89d32030c',
                    'split': 'train',
                    'files': ['full/train-00000-of-00001.parquet'],
                    'config': 'full'}}}

PAPER_FLAN_SHARDS = {
    "cot_fsopt_data": 1, "cot_zsopt_data": 1,
    "dialog_fsopt_data": 63, "dialog_zsopt_data": 7,
    "flan_fsnoopt_data": 165, "flan_fsopt_data": 395,
    "flan_zsnoopt_data": 78, "flan_zsopt_data": 83,
    "niv2_fsopt_data": 66, "niv2_zsopt_data": 18,
    "t0_fsnoopt_data": 284, "t0_fsopt_data": 741,
    "t0_zsnoopt_data": 124, "t0_zsopt_data": 131,
}
PAPER_FLAN_FILES = [f"{name}/part.{index}.parquet"
                    for name, count in sorted(PAPER_FLAN_SHARDS.items())
                    for index in range(count)]


PAPER_SOURCE_FILES = {'tulu': ['data/train-00000-of-00003-99ee8754042a69f6.parquet',
          'data/train-00001-of-00003-278198836de5994c.parquet',
          'data/train-00002-of-00003-a52de323599d586a.parquet'],
 'oasst1': ['data/train-00000-of-00001-b42a775f407cee45.parquet'],
 'codealpaca': ['code_alpaca_20k.json'],
 'dolly': ['databricks-dolly-15k.jsonl'],
 'wizardlm': ['alpaca_evol_instruct_70k.json']}
PAPER_OPENORCA_PARTITIONS = {
    "gpt4": "1M-GPT4-Augmented.parquet",
    "gpt35": "3_5M-GPT3_5-Augmented.parquet",
}


def _paper_source_inputs(name):
    hf = {"path": PAPER_SOURCES[name][0], "revision": PAPER_SOURCE_REVISIONS[name],
          "split": "train"}
    if name == "flan":
        return {"hf": {**hf, "partition_shards": PAPER_FLAN_SHARDS}, "stratum_key": "_task_name"}
    if name == "openorca":
        return {"partitions": [{"stratum": stratum, "hf": {**hf, "files": [filename]}}
                               for stratum, filename in PAPER_OPENORCA_PARTITIONS.items()]}
    result = {"hf": {**hf, "files": PAPER_SOURCE_FILES[name]}}
    if name == "tulu":
        result["stratum_key"] = "dataset"
    return result


def _hf_files(hf):
    """Expand a compact complete-release declaration in stable partition order."""
    if "partition_shards" not in hf:
        return hf.get("files")
    if "files" in hf:
        raise ValueError("declare hf.files or hf.partition_shards, not both")
    partitions = hf["partition_shards"]
    if not isinstance(partitions, dict) or not partitions or any(
        not isinstance(name, str) or type(count) is not int or count < 1
        for name, count in partitions.items()
    ):
        raise ValueError("hf.partition_shards requires positive shard counts by partition")
    return [f"{name}/part.{index}.parquet" for name, count in sorted(partitions.items())
            for index in range(count)]


def paper_protocol_deviations(config):
    """List declared departures from the paper before loading any source data."""
    deviations = []
    if config.get("seed", 0) != 0:
        deviations.append("pool and sketch seed must be 0")
    if set(config.get("tasks", {})) != PAPER_TASKS:
        deviations.append("all four paper tasks must be declared")
    for name, (release, revision, quota) in PAPER_SOURCES.items():
        spec = config.get("sources", {}).get(name, {})
        declared = spec.get("revision", spec.get("hf", {}).get("revision", ""))
        if declared != PAPER_SOURCE_REVISIONS[name]:
            deviations.append(f"{name}: revision must equal {PAPER_SOURCE_REVISIONS[name]}")
        if int(spec.get("quota", quota)) != quota:
            deviations.append(f"{name}: final quota must be {quota}")
        for part in [spec, *spec.get("partitions", [])]:
            hf = part.get("hf")
            if not hf and "partitions" not in part:
                deviations.append(f"{name}: strict inputs require a pinned Hugging Face source")
            if hf and (hf.get("path") != release or hf.get("revision") != PAPER_SOURCE_REVISIONS[name]):
                deviations.append(f"{name}: Hugging Face source must use {release}@{revision}")
            if hf and hf.get("split", "train") != "train":
                deviations.append(f"{name}: Hugging Face split must be train")
        if name == "flan":
            expected_hf = {"path": release, "revision": PAPER_SOURCE_REVISIONS[name],
                           "split": "train", "partition_shards": PAPER_FLAN_SHARDS}
            if spec.get("hf") != expected_hf or "partitions" in spec:
                deviations.append("flan: requires all shards of the pinned release partitions")
            if spec.get("stratum_key") != "_task_name":
                deviations.append("flan: proportions must use the released _task_name field")
        inputs = {key: spec[key] for key in
                  ("hf", "partitions", "path", "files", "source_shards", "stratum_key", "id_key")
                  if key in spec}
        if inputs != _paper_source_inputs(name):
            deviations.append(f"{name}: complete pinned source files, partitions and identity fields are required")
        if spec.get("file_sampling"):
            deviations.append(f"{name}: strict source proportions require the complete release scope")
        if spec.get("on_stratum_shortfall", "error") != "error":
            deviations.append(f"{name}: stratum quotas must remain fixed; shortfalls must error")
    for name, spec in config.get("tasks", {}).items():
        if int(spec.get("sketch_size", 32)) != 32:
            deviations.append(f"{name}: sketch size must be 32")
        for split, expected in PAPER_TASK_INPUTS.get(name, {}).items():
            if spec.get(split) != {"hf": expected}:
                deviations.append(f"{name}/{split}: requires the pinned official dataset, revision, split and files")
    mbpp = config.get("humaneval_sketch", {}).get("mbpp", {})
    if mbpp != {"hf": PAPER_TASK_INPUTS["mbpp"]["train"], "id_key": "task_id"}:
        deviations.append("MBPP sketch requires the pinned full/train source and task_id")
    return deviations


def _join(*parts):
    return "\n".join(str(p).strip() for p in parts if p is not None and str(p).strip())


def _normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _content(row):
    return _join(row["instruction"], row["response"])


def _views(row, prompt):
    texts = [_content(row)] + ([row["instruction"]] if prompt else [])
    meta = row.get("meta", {})
    tests = meta.get("tests") or ([meta["test"]] if meta.get("test") else [])
    if isinstance(tests, str):
        tests = [tests]
    if tests:
        texts.append(_join(*tests))
    return texts


def _exact(text):
    return hashlib.sha256(unicodedata.normalize("NFKC", text).strip().encode()).hexdigest()


def _shingles(text, n):
    tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def ast_signatures(row):
    """Alpha-normalized complete Python functions, excluding docstrings/comments."""
    signatures = set()
    for text in (row["response"], _join(row["instruction"], row["response"])):
        candidates = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S) or [text]
        for code in candidates:
            try:
                tree = ast.parse(code)
            except (SyntaxError, ValueError):
                continue
            functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for function in functions:
                names = {}
                bound = {node.id for node in ast.walk(function)
                         if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
                bound.update(node.arg for node in ast.walk(function) if isinstance(node, ast.arg))
                bound.add(function.name)

                def rename(name):
                    return names.setdefault(name, f"v{len(names)}")

                class Normalize(ast.NodeTransformer):
                    def visit_Name(self, node):
                        if node.id in bound:
                            node.id = rename(node.id)
                        return node

                    def visit_arg(self, node):
                        node.arg = rename(node.arg)
                        return self.generic_visit(node)

                    def visit_FunctionDef(self, node):
                        node.name = rename(node.name)
                        node.decorator_list = []
                        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                            node.body = node.body[1:]
                        return self.generic_visit(node)

                    visit_AsyncFunctionDef = visit_FunctionDef

                normalized = Normalize().visit(function)
                signatures.add(_exact(ast.dump(normalized, include_attributes=False)))
    return signatures


class PromptOverlapIndex:
    """Find complete prompts inside wrappers or few-shot demonstrations.

    Short generic prompts require equality of the whole instruction. Containment
    requires at least 13 words, and matches the entire prompt, including choices.
    """

    def __init__(self, *, min_words=13):
        self.min_words = min_words
        self.exact = {}
        self.prefixes = defaultdict(list)

    @staticmethod
    def tokens(text):
        return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))

    def add(self, row):
        tokens = self.tokens(row["instruction"])
        if not tokens:
            return
        identity = row.get("sample_id", _exact(row["instruction"]))
        self.exact[tokens] = identity
        if len(tokens) >= self.min_words:
            self.prefixes[tokens[:self.min_words]].append((tokens, identity))

    def match(self, row):
        prompt = self.tokens(row["instruction"])
        if prompt in self.exact:
            return {"reason": "prompt_exact", "sketch_id": self.exact[prompt]}
        tokens = self.tokens(_content(row))
        for position in range(len(tokens) - self.min_words + 1):
            prefix = tokens[position:position + self.min_words]
            for other, identity in self.prefixes.get(prefix, ()):
                if tokens[position:position + len(other)] == other:
                    return {"reason": "prompt_containment", "sketch_id": identity}
        return None


class SimilarityIndex:
    """Exact/normalized, 13-gram Jaccard, and verified 128-permutation MinHash LSH."""

    def __init__(self, *, use_13gram=False, use_ast=False, use_minhash=True, threshold=.8,
                 seed=0, use_prompt_containment=False):
        try:
            from datasketch import MinHashLSH
        except ImportError as exc:
            raise ImportError("Install data preparation dependencies: pip install '.[data]'") from exc
        self.lsh = MinHashLSH(threshold=threshold, num_perm=128)
        self.exact, self.normalized, self.ast = set(), set(), set()
        self.shingles, self.grams, self.postings = [], [], defaultdict(set)
        self.use_13gram, self.use_ast, self.threshold, self.seed = use_13gram, use_ast, threshold, seed
        self.use_minhash = use_minhash
        self.prompt_index = PromptOverlapIndex() if use_prompt_containment else None

    def _minhash(self, shingles):
        from datasketch import MinHash
        mh = MinHash(num_perm=128, seed=self.seed)
        mh.update_batch([x.encode() for x in sorted(shingles)])
        return mh

    def reason(self, row, *, prompt=False):
        if self.prompt_index is not None and (match := self.prompt_index.match(row)):
            return match["reason"]
        if self.use_ast and ast_signatures(row) & self.ast:
            return "ast"
        texts = _views(row, prompt)
        for text in texts:
            if _exact(text) in self.exact:
                return "exact"
            norm = _normalized(text)
            if norm and _exact(norm) in self.normalized:
                return "normalized"
            if self.use_13gram and len(re.findall(r"\w+", text)) >= 13:
                grams = _shingles(text, 13)
                overlaps = Counter(k for gram in grams for k in self.postings.get(gram, ()))
                for key, intersection in overlaps.items():
                    if intersection / (len(grams) + len(self.grams[key]) - intersection) >= .5:
                        return "13gram"
            shingles = _shingles(text, 5)
            if shingles and self.use_minhash:
                for key in self.lsh.query(self._minhash(shingles)):
                    other = self.shingles[key]
                    if len(shingles & other) / len(shingles | other) >= self.threshold:
                        return "minhash"
        return None

    def add(self, row, *, prompt=False):
        if self.prompt_index is not None:
            self.prompt_index.add(row)
        if self.use_ast:
            self.ast.update(ast_signatures(row))
        for text in _views(row, prompt):
            self.exact.add(_exact(text))
            self.normalized.add(_exact(_normalized(text)))
            shingles = _shingles(text, 5)
            if not shingles:
                continue
            key = len(self.shingles)
            self.shingles.append(shingles)
            if self.use_minhash:
                self.lsh.insert(key, self._minhash(shingles))
            grams = _shingles(text, 13) if self.use_13gram and len(re.findall(r"\w+", text)) >= 13 else set()
            self.grams.append(grams)
            for gram in grams:
                self.postings[gram].add(key)


def _read_file(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            yield from batch.to_pylist()
    elif path.suffix == ".json":
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError(f"{path}: JSON exports must contain an array of records")
        yield from rows
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _raw_records(spec, base, cache_dir):
    """Yield records with the input partition provenance preserved."""
    if "partitions" in spec:
        for partition in spec["partitions"]:
            for record, index, stratum, origin in _raw_records(partition, base, cache_dir):
                yield record, index, partition.get("stratum", stratum), origin
        return
    if "hf" in spec:
        hf = spec["hf"]
        if not hf.get("revision"):
            raise ValueError("HF sources must pin a revision")
        files = _hf_files(hf)
        if files is not None:
            from concurrent.futures import ThreadPoolExecutor
            from huggingface_hub import hf_hub_download

            if not isinstance(files, list) or not files or any(
                not isinstance(name, str) or any(c in name for c in "*?[]") for name in files
            ):
                raise ValueError("hf.files must list explicit, revision-pinned filenames")
            def download(filename):
                return Path(hf_hub_download(repo_id=hf["path"], repo_type="dataset",
                    revision=hf["revision"], filename=filename, cache_dir=str(cache_dir / "hub")))

            # Explicit filenames avoid listing a multi-thousand-shard repository.
            with ThreadPoolExecutor(max_workers=4) as workers:
                paths = list(workers.map(download, files))
            for filename, path in zip(files, paths):
                origin = f"hf://datasets/{hf['path']}@{hf['revision']}/{filename}"
                for i, record in enumerate(_read_file(path)):
                    yield record, f"{filename}:{i}", hf.get("stratum"), origin
            return
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError("HF downloads require pip install '.[data]'") from exc
        dataset = load_dataset(hf["path"], name=hf.get("config"), split=hf.get("split", "train"),
                               revision=hf["revision"], cache_dir=str(cache_dir),
                               streaming=hf.get("streaming", False), data_files=hf.get("data_files"))
        for i, record in enumerate(dataset):
            yield record, str(i), hf.get("stratum"), f"hf://datasets/{hf['path']}@{hf['revision']}/{hf.get('config', 'default')}/{hf.get('split', 'train')}"
    else:
        files = spec.get("files") or [{"path": spec["path"], "stratum": spec.get("stratum")}]
        for entry in files:
            entry = {"path": entry} if isinstance(entry, str) else entry
            path = Path(os.path.expandvars(entry["path"])).expanduser()
            if not path.is_absolute():
                path = base / path
            for i, record in enumerate(_read_file(path)):
                yield record, f"{path.name}:{i}", entry.get("stratum"), str(path)


def _task_records(task, spec, base, cache_dir):
    """Normalize task content while keeping the exact upstream row identity."""
    for raw, index, _, origin in _raw_records(spec, base, cache_dir):
        row = dict(normalize_record(raw, task))
        row["meta"] = {**row.get("meta", {}),
                       "source_id": str(raw.get("task_id", raw.get("id", index))),
                       "origin": origin,
                       "revision": spec.get("revision", spec.get("hf", {}).get("revision"))}
        yield row


def _source_records(name, spec, base, cache_dir):
    raw = _raw_records(spec, base, cache_dir)
    if name == "oasst1":
        nodes = {}
        for record, index, stratum, origin in raw:
            nodes[str(record.get("message_id", index))] = (record, index, stratum, origin)
        children = defaultdict(list)
        for value in nodes.values():
            record = value[0]
            if record.get("role") == "assistant" and record.get("lang", "en") == "en" and record.get("review_result") is True and not record.get("deleted", False):
                children[str(record.get("parent_id"))].append(value)
        for parent_id, options in children.items():
            parent = nodes.get(parent_id)
            if parent is None or parent[0].get("role") != "prompter" or parent[0].get("lang", "en") != "en" or parent[0].get("deleted", False):
                continue
            record, index, _, origin = min(options, key=lambda x: (x[0].get("rank") if x[0].get("rank") is not None else float("inf"), str(x[0].get("message_id", x[1]))))
            turns, current, visited = [], parent[0], set()
            valid, expected_role = True, "prompter"
            while current is not None:
                ident = str(current.get("message_id"))
                if ident in visited:
                    raise ValueError("cycle in OASST conversation tree")
                visited.add(ident)
                if (current.get("lang", "en") != "en" or current.get("deleted", False)
                        or current.get("role") != expected_role):
                    valid = False
                    break
                turns.append(f"{current.get('role', 'user')}: {current['text']}")
                parent_id = current.get("parent_id")
                ancestor = nodes.get(str(parent_id))
                if parent_id is not None and ancestor is None:
                    valid = False
                    break
                if parent_id is None and current.get("role") != "prompter":
                    valid = False
                    break
                current = ancestor[0] if ancestor else None
                expected_role = "assistant" if expected_role == "prompter" else "prompter"
            if not valid:
                continue
            yield _row(name, record.get("message_id", index), "all", _join(*reversed(turns)), record["text"], origin, spec)
        return
    for record, index, file_stratum, origin in raw:
        native_id = str(record.get(spec.get("id_key", "id"), index))
        stratum = file_stratum if file_stratum is not None else record.get(spec.get("stratum_key", {"flan": "task", "tulu": "dataset", "openorca": "partition"}.get(name, "")))
        if name in {"flan", "tulu", "openorca"} and stratum is None:
            raise ValueError(f"{name}: declare stratum_key or files[].stratum for every released partition")
        stratum = str(stratum) if stratum is not None else "all"
        if name == "flan":
            instruction, response = record["inputs"], record["targets"]
        elif name == "openorca":
            instruction, response = _join(record.get("system_prompt"), record["question"]), record["response"]
        elif name == "tulu":
            turns = []
            expected = "user"
            for turn_i, message in enumerate(record["messages"]):
                role = message["role"]
                if role == "system" and not turns:
                    turns.append(f"system: {message['content']}")
                    continue
                if role != expected:
                    raise ValueError(f"Tulu {native_id}: expected alternating user/assistant messages")
                if role == "assistant":
                    yield _row(name, f"{native_id}/turn-{turn_i}", stratum, _join(*turns), message["content"], origin, spec)
                turns.append(f"{role}: {message['content']}")
                expected = "assistant" if role == "user" else "user"
            continue
        elif name == "codealpaca":
            instruction, response = _join(record["instruction"], record.get("input")), record["output"]
        elif name == "dolly":
            instruction, response = _join(record["instruction"], record.get("context")), record["response"]
        elif name == "wizardlm":
            instruction, response = record["instruction"], record["output"]
        elif name == "mbpp":
            instruction, response = record["text"], record["code"]
        else:
            raise ValueError(f"unknown source {name!r}")
        row = _row(name, native_id, stratum, instruction, response, origin, spec)
        if name == "mbpp":
            row["meta"]["tests"] = record.get("test_list", [])
        yield row


def _row(name, native_id, stratum, instruction, response, origin, spec):
    if not isinstance(instruction, str) or not isinstance(response, str):
        raise ValueError(f"{name}/{native_id}: instruction and response must be strings")
    return {"instruction": instruction.strip(), "response": response.strip(), "source": name,
            "language": "en" if name == "oasst1" else None,
            "meta": {"source_id": str(native_id), "stratum": stratum, "origin": origin,
                     "revision": spec.get("revision", spec.get("hf", {}).get("revision"))}}


def _length_sample(rows, n, seed):
    ordered = sorted(rows, key=lambda r: len(r["response"]))
    thirds = [ordered[:len(rows) // 3], ordered[len(rows) // 3:2 * len(rows) // 3], ordered[2 * len(rows) // 3:]]
    rng = random.Random(seed)
    result = []
    for i, group in enumerate(thirds):
        count = n // 3 + (i < n % 3)
        if len(group) < count:
            raise ValueError(f"insufficient eligible sketch rows in length tercile {i}: need {count}, have {len(group)}")
        result.extend(rng.sample(group, count))
    return result


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _largest_remainder(counts, quota):
    names = sorted(counts)
    exact = np.array([counts[k] for k in names], dtype=float) * quota / sum(counts.values())
    rounded = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - rounded), kind="stable")[:quota - int(rounded.sum())]:
        rounded[i] += 1
    return {name: int(value) for name, value in zip(names, rounded)}


def _prepare_paper_data(manifest_path, output_dir, *, cache_dir=None, strict_paper=False):
    """Prepare pool.jsonl, train/eval exports, sketches, and source provenance.

    Required manifest fields: sources (seven named source specs), tasks (named
    train/eval specs), and humaneval_sketch.mbpp. Each source provides path/files
    or hf, its pinned revision, and an optional quota override for small runs.
    Source records are spooled in SQLite; text stays on disk during quota sampling.
    """
    manifest_path, output_dir = Path(manifest_path), Path(output_dir).expanduser()
    manifest_bytes = manifest_path.read_bytes()
    config = json.loads(manifest_bytes)
    deviations = paper_protocol_deviations(config)
    if strict_paper and deviations:
        raise ValueError("paper data protocol mismatch: " + "; ".join(deviations))
    base = manifest_path.parent
    inputs_sha256 = input_fingerprints(config, base)
    cache_dir = Path(cache_dir or Path.home() / ".cache/pcu-select/datasets").expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 0))
    excluded_ids = config.get("semantic_exclusion_ids", [])
    if not isinstance(excluded_ids, list) or not all(isinstance(sid, str) for sid in excluded_ids):
        raise ValueError("semantic_exclusion_ids must be a list of reviewed candidate sample IDs")
    excluded_ids = set(excluded_ids)
    sources = config["sources"]
    missing = set(PAPER_SOURCES) - set(sources)
    if missing:
        raise ValueError(f"manifest must declare all seven pool sources; missing {sorted(missing)}")
    for name, spec in sources.items():
        if name not in PAPER_SOURCES:
            raise ValueError(f"unknown pool source {name!r}")
        if not spec.get("revision", spec.get("hf", {}).get("revision")):
            raise ValueError(f"{name}: record the upstream revision")
        if spec.get("on_stratum_shortfall", "error") != "error":
            raise ValueError(f"{name}: on_stratum_shortfall must be error; keep fixed stratum quotas")
    eval_index = SimilarityIndex(use_13gram=True, use_ast=True, seed=seed,
                                 use_prompt_containment=True)
    evaluations = {}
    for task, spec in config["tasks"].items():
        rows = list(_task_records(task, spec["eval"], base, cache_dir))
        if not rows:
            raise ValueError(f"{task}: empty evaluation set")
        if strict_paper and task == "humaneval" and len(rows) != 164:
            raise ValueError("paper HumanEval evaluation requires all 164 problems")
        evaluations[task] = rows
        for row in rows:
            eval_index.add(row, prompt=True)
        _write_jsonl(output_dir / "eval" / f"{task}.jsonl", rows)
    database = cache_dir / f"paper-pool-{stable_hash(str(output_dir.resolve()))}.sqlite"
    connection = sqlite3.connect(database)
    try:
        connection.execute("DROP TABLE IF EXISTS candidates")
        connection.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY, source TEXT, stratum TEXT, native_id TEXT, row TEXT)")
        for name in PAPER_SOURCES:
            spec = sources[name]
            print(f"Preparing source {name}...", flush=True)
            count = 0
            for row in _source_records(name, spec, base, cache_dir):
                if row["instruction"] and row["response"]:
                    connection.execute("INSERT INTO candidates (source,stratum,native_id,row) VALUES (?,?,?,?)",
                                       (name, row["meta"]["stratum"], row["meta"]["source_id"], json.dumps(row, ensure_ascii=False)))
                    count += 1
                    if count % 500000 == 0:
                        print(f"  {name}: {count} candidates read", flush=True)
            connection.commit()
            print(f"  {name}: {count} nonempty candidate records", flush=True)
        connection.execute("CREATE INDEX candidates_bucket ON candidates(source,stratum)")
        sketches = {}
        sketch_index = SimilarityIndex(use_ast=True, use_minhash=False, seed=seed,
                                       use_prompt_containment=True)
        for task, spec in config["tasks"].items():
            n = int(spec.get("sketch_size", 32))
            if task == "humaneval":
                if n % 2:
                    raise ValueError("HumanEval sketch size must be even")
                mbpp_spec = config["humaneval_sketch"]["mbpp"]
                if not mbpp_spec.get("revision", mbpp_spec.get("hf", {}).get("revision")):
                    raise ValueError("MBPP sketch source must pin a revision")
                code_eval_index = SimilarityIndex(use_ast=True, use_minhash=False, seed=seed,
                                                 use_prompt_containment=True)
                for eval_row in evaluations["humaneval"]:
                    code_eval_index.add(eval_row, prompt=True)
                mbpp = list(_source_records("mbpp", mbpp_spec, base, cache_dir))
                code = [json.loads(row[0]) for row in connection.execute("SELECT row FROM candidates WHERE source='codealpaca'")]
                chosen = []
                chosen_index = SimilarityIndex(use_ast=True, use_minhash=False, seed=seed)
                for rows in (mbpp, code):
                    unique = SimilarityIndex(use_ast=True, use_minhash=False, seed=seed)
                    eligible = []
                    for row in rows:
                        if (not code_eval_index.reason(row, prompt=True) and not unique.reason(row)
                                and not chosen_index.reason(row)):
                            eligible.append(row)
                            unique.add(row)
                    picked = _length_sample(eligible, n // 2, seed)
                    chosen.extend(picked)
                    for item in picked:
                        chosen_index.add(item)
            else:
                rows = list(_task_records(task, spec["train"], base, cache_dir))
                unique = SimilarityIndex(seed=seed)
                eligible = []
                for row in rows:
                    if not eval_index.reason(row, prompt=True) and not unique.reason(row):
                        eligible.append(row)
                        unique.add(row)
                chosen = _length_sample(eligible, n, seed)
            for row in chosen:
                sketch_index.add(row, prompt=True)
            samples = [Sample(sample_id_of(r["instruction"], r["response"], r.get("source")),
                              r["instruction"], r["response"], r.get("source"), r.get("language"), r.get("meta", {})) for r in chosen]
            sketch = ValidationSketch(stable_hash({"name": task, "samples": [asdict(s) for s in samples]}), samples, seed)
            save_sketch(sketch, output_dir / "task/sketches" / f"{task}_{seed}.json")
            _write_jsonl(output_dir / "train" / f"{task}.jsonl", [asdict(s) for s in samples])
            sketches[task] = {"task_id": sketch.task_id, "size": len(samples), "sample_ids": [s.sample_id for s in samples]}
        pool_index = SimilarityIndex(seed=seed)
        selected, provenance, rejected = [], {}, Counter()
        for name in PAPER_SOURCES:
            spec = sources[name]
            counts = dict(connection.execute("SELECT stratum,COUNT(*) FROM candidates WHERE source=? GROUP BY stratum", (name,)))
            quota = int(spec.get("quota", PAPER_SOURCES[name][2]))
            if quota < 0 or not counts:
                raise ValueError(f"{name}: invalid quota or no eligible source records")
            allocations = _largest_remainder(counts, quota)
            print(f"Sampling {name}: quota={quota}, strata={len(counts)}", flush=True)
            # Keep only compact IDs/bucket codes in RAM. Once a stratum is full,
            # do not randomly read its potentially long text from SQLite again.
            names = sorted(counts)
            codes = {stratum: i for i, stratum in enumerate(names)}
            ids, buckets = array("q"), array("I")
            for row_id, stratum in connection.execute(
                "SELECT id,stratum FROM candidates WHERE source=? ORDER BY id", (name,)
            ):
                ids.append(row_id)
                buckets.append(codes[stratum])
            order = np.random.Generator(np.random.PCG64(seed)).permutation(len(ids))
            retained = Counter()
            retained_total = 0
            for position in order:
                row_id = ids[position]
                stratum = names[buckets[position]]
                if retained[stratum] >= allocations[stratum]:
                    continue
                payload = connection.execute("SELECT row FROM candidates WHERE id=?", (row_id,)).fetchone()[0]
                row = json.loads(payload)
                sample_id = sample_id_of(row["instruction"], row["response"], name)
                if sample_id in excluded_ids:
                    rejected[f"{name}:semantic_review"] += 1
                    continue
                reason = eval_index.reason(row, prompt=True)
                if reason:
                    rejected[f"{name}:eval:{reason}"] += 1
                    continue
                reason = sketch_index.reason(row, prompt=True)
                if reason:
                    rejected[f"{name}:sketch:{reason}"] += 1
                    continue
                reason = pool_index.reason(row)
                if reason:
                    rejected[f"{name}:pool:{reason}"] += 1
                    continue
                pool_index.add(row)
                row["sample_id"] = sample_id
                selected.append(row)
                retained[stratum] += 1
                retained_total += 1
                if retained_total % 10000 == 0:
                    print(f"  {name}: retained {retained_total}/{quota}", flush=True)
                if retained_total == quota:
                    break
            deficits = {s: n - retained[s] for s, n in allocations.items() if retained[s] < n}
            if retained_total < quota:
                raise ValueError(f"{name}: source/stratum exhausted after filtering; quota shortfall {deficits}; supply more eligible rows from the same release or explicitly adjust manifest quotas")
            provenance[name] = {"public_release": PAPER_SOURCES[name][0], "input": spec,
                                "eligible_rows": sum(counts.values()), "quota": quota,
                                "stratum_eligible": counts, "stratum_retained": dict(retained),
                                "stratum_targets": allocations, "stratum_shortfalls": {},
                                "stratum_backfill": {}}
        _write_jsonl(output_dir / "pool.jsonl", selected)
        report = {"schema_version": 1, "seed": seed, "pool_rows": len(selected),
                  "paper_protocol": {"strict": strict_paper, "deviations": deviations},
                  "benchmark_neighbor_audit": {"status": "pending", "neighbors_per_item": 20,
                      "encoder": "sentence-transformers/all-mpnet-base-v2"},
                  "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                  "sources": provenance, "sketches": sketches, "rejected": dict(rejected),
                  "semantic_exclusion_ids": sorted(excluded_ids),
                  "filter": {"minhash_permutations": 128, "minhash_jaccard": .8,
                             "sketch_prompt_containment_min_words": 13,
                             "eval_prompt_containment_min_words": 13,
                             "minhash_shingle_words": 5, "eval_ngram_words": 13,
                             "eval_ngram_jaccard": .5, "ast_normalization": "alpha-normalized complete functions"},
                  "inputs_sha256": inputs_sha256,
                  "pool_sha256": sha256_file(output_dir / "pool.jsonl")}
        report["artifacts_sha256"] = {
            str(path.relative_to(output_dir)): sha256_file(path)
            for path in sorted(output_dir.rglob("*")) if path.is_file()
        }
        if strict_paper:
            (output_dir / "protocol_manifest.json").write_bytes(manifest_bytes)
        (output_dir / "provenance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report
    finally:
        connection.close()
        database.unlink(missing_ok=True)


def prepare_paper_data(manifest_path, output_dir, *, cache_dir=None, strict_paper=False):
    """Publish generated files only after all seven source quotas are satisfied."""
    import tempfile

    destination = Path(output_dir).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper-data-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        report = _prepare_paper_data(manifest_path, staging, cache_dir=cache_dir,
                                     strict_paper=strict_paper)
        files = sorted(staging.rglob("*"), key=lambda p: p.name == "provenance.json")
        for path in files:
            if path.is_file():
                target = destination / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
    return report
