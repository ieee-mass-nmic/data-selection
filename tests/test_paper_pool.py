"""Seven-source conversion, quota backfill, and benchmark decontamination."""
import json
from pathlib import Path

import pytest

pytest.importorskip("datasketch")

from pcu_select.data.paper_pool import (
    PAPER_SOURCES, SimilarityIndex, _largest_remainder, ast_signatures,
    paper_protocol_deviations, prepare_paper_data,
)


def row(instruction, response):
    return {"instruction": instruction, "response": response}


def test_filters_detect_normalization_13grams_minhash_and_code():
    index = SimilarityIndex(use_13gram=True, use_ast=True)
    original = row("Hello, WORLD!", "Answer.")
    index.add(original)
    assert index.reason(row("hello world", "answer")) == "normalized"
    long = " ".join(f"token{i}" for i in range(50))
    index.add(row(long, ""))
    changed = " ".join([*(f"token{i}" for i in range(40)), *(f"changed{i}" for i in range(10))])
    assert index.reason(row(changed, "")) == "13gram"
    near = SimilarityIndex()
    near.add(row(long, ""))
    assert near.reason(row(long + " final", "")) == "minhash"
    index.add(row("sort", "def arrange(values):\n    return sorted(values)"))
    assert index.reason(row("order", "def another(items):\n    return sorted(items)")) == "ast"
    assert ast_signatures(row("", "def f(x):\n    return sorted(x)")) != ast_signatures(row("", "def f(x):\n    return reversed(x)"))


def test_largest_remainder_preserves_totals():
    assert _largest_remainder({"a": 5, "b": 3, "c": 2}, 7) == {"a": 4, "b": 2, "c": 1}


def test_sketch_filter_catches_wrapped_and_embedded_prompts():
    index = SimilarityIndex(use_ast=True, use_minhash=False, use_prompt_containment=True)
    prompt = ("Nellie had 380 legos, but she lost 57 of them and gave her sister "
              "24 legos. How many legos does she have now?")
    index.add(row(prompt, "380 - 57 - 24 = 299"), prompt=True)
    for candidate in [
        row("user: " + prompt + " Give reasons before answering.", "299"),
        row("Here are worked examples.\n" + prompt + "\nAnswer: 299\nNow solve another problem.", "0"),
        row("Explain this example", prompt.upper().replace("380", "３８０") + " The answer is 299."),
    ]:
        assert index.reason(candidate, prompt=True) == "prompt_containment"
    assert index.reason(row(prompt.replace("380", "381"), "300"), prompt=True) is None


@pytest.mark.parametrize("field", ["inputs", "targets"])
def test_preparation_rejects_complete_benchmark_inside_long_wrappers(tmp_path, field):
    manifest = make_fixture(tmp_path / "exports")
    config = json.loads(manifest.read_text())
    prompt = "A market sells twelve apples every morning and five more every evening how many apples are sold daily"
    evaluation = row(prompt, "17")
    Path(config["tasks"]["gsm8k"]["eval"]["path"]).write_text(json.dumps(evaluation) + "\n")
    wrapper = " ".join(f"padding{i}" for i in range(300)) + " " + prompt + " another example"
    # The previous Jaccard-only route misses the complete test question.
    previous = SimilarityIndex(use_13gram=True, use_ast=True)
    previous.add(evaluation, prompt=True)
    probe = row(wrapper, "different") if field == "inputs" else row("different", wrapper)
    assert previous.reason(probe, prompt=True) is None
    source = Path(config["sources"]["flan"]["path"])
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for item in rows:
        item[field] = wrapper
    source.write_text("".join(json.dumps(item) + "\n" for item in rows))
    with pytest.raises(ValueError, match="flan: source/stratum exhausted"):
        prepare_paper_data(manifest, tmp_path / "prepared", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "prepared").exists()


def test_prompt_containment_does_not_match_generic_stems_or_partial_choices():
    from pcu_select.data.paper_pool import PromptOverlapIndex
    index = PromptOverlapIndex()
    stem = "Which of the following statements is correct?"
    index.add(row(stem, "A"))
    assert index.match(row("Question: " + stem + " A: red B: blue", "B")) is None
    full = stem + "\nA: The moon is a star. B: The sun is a star."
    index.add(row(full, "B"))
    assert index.match(row("Question: " + full, "B"))["reason"] == "prompt_containment"
    assert index.match(row("Question: " + full.replace("moon", "earth"), "B")) is None


def make_fixture(root):
    root.mkdir(parents=True, exist_ok=True)

    def write(name, records):
        path = root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return str(path)

    sources = {}
    for source, (_, revision, _) in PAPER_SOURCES.items():
        rows = []
        for i in range(12):
            instruction, response = f"{source} operation {i}", f"distinctive {source} completion {i}"
            if source == "flan":
                value = {"inputs": instruction, "targets": response, "task": str(i % 2)}
            elif source == "openorca":
                value = {"system_prompt": "", "question": instruction, "response": response, "partition": str(i % 2)}
            elif source == "tulu":
                value = {"messages": [{"role": "user", "content": instruction}, {"role": "assistant", "content": response}], "dataset": str(i % 2)}
            elif source == "oasst1":
                rows.extend([
                    {"message_id": f"p{i}", "role": "prompter", "text": instruction, "lang": "en", "parent_id": None},
                    {"message_id": f"a{i}", "role": "assistant", "text": response, "lang": "en", "parent_id": f"p{i}", "rank": 0, "review_result": True},
                    {"message_id": f"b{i}", "role": "assistant", "text": "lower ranked reply", "lang": "en", "parent_id": f"p{i}", "rank": 1, "review_result": True},
                ])
                continue
            elif source == "codealpaca":
                value = {"instruction": instruction, "input": "", "output": f"def code_{i}(x):\n    return x + {i}"}
            elif source == "dolly":
                value = {"instruction": instruction, "context": "", "response": response}
            else:
                value = {"instruction": instruction, "output": response}
            value["id"] = f"{source}-{i}"
            rows.append(value)
        sources[source] = {"path": write(source, rows), "revision": revision, "quota": 2}
    tasks = {}
    for task in ["gsm8k", "mmlu", "tydiqa"]:
        train = [row(f"{task} training question {i}", f"task {i} " + "length " * (i + 1)) for i in range(9)]
        evaluation = [row(f"{task} heldout benchmark item", f"unique test answer {task}")]
        tasks[task] = {"train": {"path": write(f"{task}_train", train)}, "eval": {"path": write(f"{task}_eval", evaluation)}, "sketch_size": 3}
    tasks["humaneval"] = {"eval": {"path": write("humaneval_eval", [row("independent eval", "def heldout(x):\n    return x * 999")])}, "sketch_size": 6}
    mbpp = [{"task_id": i, "text": f"MBPP programming problem {i}", "code": f"def mbpp_{i}(x):\n    return x * {i + 50}", "test_list": [f"assert mbpp_{i}(0) == 0"]} for i in range(12)]
    config = {"seed": 0, "sources": sources, "tasks": tasks,
              "humaneval_sketch": {"mbpp": {"path": write("mbpp", mbpp), "revision": "4bb6404f", "id_key": "task_id"}}}
    path = root / "manifest.json"
    path.write_text(json.dumps(config))
    return path


def test_seven_sources_disjoint_balanced_and_reproducible(tmp_path):
    manifest = make_fixture(tmp_path / "exports")
    output = tmp_path / "prepared"
    first = prepare_paper_data(manifest, output, cache_dir=tmp_path / "cache")
    assert first["pool_rows"] == 14
    assert all(s["quota"] == 2 for s in first["sources"].values())
    for source in ["flan", "openorca", "tulu"]:
        assert first["sources"][source]["stratum_retained"] == {"0": 1, "1": 1}
    pool = [json.loads(line) for line in (output / "pool.jsonl").read_text().splitlines()]
    sketch = json.loads((output / "task/sketches/humaneval_0.json").read_text())["samples"]
    assert sum(x["source"] == "mbpp" for x in sketch) == 3
    assert sum(x["source"] == "codealpaca" for x in sketch) == 3
    blocked = set().union(*(ast_signatures(x) for x in sketch))
    assert not any(ast_signatures(x) & blocked for x in pool)
    assert all(x["meta"]["source_id"] and x["meta"]["revision"] for x in pool)
    assert all(x["response"] != "lower ranked reply" for x in pool)
    second = prepare_paper_data(manifest, output, cache_dir=tmp_path / "cache")
    assert first["pool_sha256"] == second["pool_sha256"]
    assert first["sketches"] == second["sketches"]
    config = json.loads(manifest.read_text())
    config["sources"] = dict(reversed(list(config["sources"].items())))
    manifest.write_text(json.dumps(config))
    reordered = prepare_paper_data(manifest, output, cache_dir=tmp_path / "cache")
    assert first["pool_sha256"] == reordered["pool_sha256"]
    excluded = next(item["sample_id"] for item in pool if item["source"] == "flan")
    config["semantic_exclusion_ids"] = [excluded]
    manifest.write_text(json.dumps(config))
    backfilled = prepare_paper_data(manifest, output, cache_dir=tmp_path / "cache")
    assert backfilled["pool_rows"] == 14
    assert backfilled["sources"]["flan"]["stratum_retained"] == {"0": 1, "1": 1}
    assert backfilled["rejected"]["flan:semantic_review"] == 1
    assert excluded not in {json.loads(line)["sample_id"] for line in (output / "pool.jsonl").read_text().splitlines()}
    config = json.loads(manifest.read_text())
    config["sources"]["codealpaca"]["quota"] = 12
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="quota shortfall"):
        prepare_paper_data(manifest, output, cache_dir=tmp_path / "cache")


def test_strict_paper_checks_all_protocol_fields_before_loading(tmp_path):
    manifest = make_fixture(tmp_path / "exports")
    config = json.loads(manifest.read_text())
    assert paper_protocol_deviations(config)
    with pytest.raises(ValueError, match="paper data protocol mismatch"):
        prepare_paper_data(manifest, tmp_path / "prepared", strict_paper=True)
    config = json.loads((Path(__file__).resolve().parents[1]
                         / "configs/data/seven_sources.hf.json").read_text())
    assert not paper_protocol_deviations(config)
    config["sources"]["flan"]["revision"] = "other"
    config["seed"] = 1
    config["tasks"].pop("mmlu")
    departures = paper_protocol_deviations(config)
    assert len(departures) == 3


@pytest.mark.parametrize("name", ["seven_sources.hf.json"])
def test_paper_manifests_share_current_quotas_and_shard_protocol(name):
    manifest = Path(__file__).resolve().parents[1] / "configs/data" / name
    config = json.loads(manifest.read_text())
    assert not paper_protocol_deviations(config)
    assert sum(source["quota"] for source in config["sources"].values()) == 300000
    config["sources"]["oasst1"]["quota"] = 30000
    assert "oasst1: final quota must be 5000" in paper_protocol_deviations(config)


def test_paper_flan_covers_the_complete_pinned_release():
    from pcu_select.data.paper_pool import PAPER_FLAN_FILES, PAPER_FLAN_SHARDS, _hf_files
    manifest = Path(__file__).resolve().parents[1] / "configs/data/seven_sources.hf.json"
    config = json.loads(manifest.read_text())
    hf = config["sources"]["flan"]["hf"]
    files = _hf_files(hf)
    assert len(files) == len(set(files)) == 2157
    assert files == PAPER_FLAN_FILES
    assert len(PAPER_FLAN_SHARDS) == 14
    assert "flan_fsopt_data/part.394.parquet" in files
    assert "t0_fsopt_data/part.740.parquet" in files
    assert not paper_protocol_deviations(config)
    hf["partition_shards"]["flan_fsopt_data"] -= 1
    assert any("all shards" in value for value in paper_protocol_deviations(config))
    hf["partition_shards"]["flan_fsopt_data"] += 1
    config["sources"]["flan"]["partitions"] = [{"hf": {
        "path": hf["path"], "revision": hf["revision"], "split": "train",
        "files": ["cot_fsopt_data/part.0.parquet"]}}]
    assert any("all shards" in value for value in paper_protocol_deviations(config))


def test_fourteen_shard_subset_is_only_a_custom_protocol():
    manifest = Path(__file__).resolve().parents[1] / "configs/data/seven_sources.hf.json"
    config = json.loads(manifest.read_text())
    spec = config["sources"]["flan"]
    spec["hf"]["files"] = [f"{name}/part.0.parquet"
                           for name in spec["hf"].pop("partition_shards")]
    spec["file_sampling"] = {"method": "one_uniform_shard_per_release_partition", "seed": 0}
    departures = paper_protocol_deviations(config)
    assert any("all shards" in value for value in departures)
    assert any("complete release scope" in value for value in departures)


def test_compact_shards_load_every_declared_file_and_preserve_origin(tmp_path, monkeypatch):
    import huggingface_hub
    from pcu_select.data.paper_pool import _raw_records
    from pcu_select.pipeline.data import _declared_origins

    downloaded = []
    def download(**kwargs):
        filename = kwargs["filename"]
        downloaded.append(filename)
        path = tmp_path / (filename.replace("/", "_") + ".jsonl")
        path.write_text(json.dumps({"id": filename}) + "\n")
        return str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    spec = {"hf": {"path": "Open-Orca/FLAN", "revision": "a" * 40,
                   "split": "train", "partition_shards": {"z": 1, "a": 2}}}
    rows = list(_raw_records(spec, tmp_path, tmp_path))
    files = ["a/part.0.parquet", "a/part.1.parquet", "z/part.0.parquet"]
    assert sorted(downloaded) == files
    assert [row[0]["id"] for row in rows] == files
    assert [row[1] for row in rows] == [filename + ":0" for filename in files]
    assert {row[3] for row in rows} == _declared_origins(spec, tmp_path)


def test_pool_scaling_uses_the_same_complete_flan_scope_and_fixed_strata():
    base = Path(__file__).resolve().parents[1] / "configs/data"
    main = json.loads((base / "seven_sources.hf.json").read_text())
    scaling = json.loads((base / "pool_scaling.hf.json").read_text())
    assert scaling["sources"]["flan"]["hf"] == main["sources"]["flan"]["hf"]
    assert all(spec.get("on_stratum_shortfall", "error") == "error"
               for spec in scaling["sources"].values())


def test_integer_zero_source_stratum_is_preserved(tmp_path):
    from pcu_select.data.paper_pool import _source_records
    source = tmp_path / "flan.jsonl"
    source.write_text(json.dumps({"inputs": "prompt", "targets": "answer", "task": 0}) + "\n")
    result = list(_source_records("flan", {"path": str(source)}, tmp_path, tmp_path))
    assert result[0]["meta"]["stratum"] == "0"


def test_oasst_english_tree_cannot_include_foreign_or_missing_ancestors(tmp_path):
    from pcu_select.data.paper_pool import _source_records
    records = [
        {"message_id": "foreign", "role": "prompter", "text": "foreign", "lang": "de", "parent_id": None},
        {"message_id": "ancestor", "role": "assistant", "text": "answer", "lang": "en", "parent_id": "foreign"},
        {"message_id": "question", "role": "prompter", "text": "English question", "lang": "en", "parent_id": "ancestor"},
        {"message_id": "reply", "role": "assistant", "text": "English answer", "lang": "en", "parent_id": "question", "rank": 0, "review_result": True},
    ]
    source = tmp_path / "oasst1.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert not list(_source_records("oasst1", {"path": str(source)}, tmp_path, tmp_path))
    source.write_text("".join(json.dumps(r) + "\n" for r in records[1:]))
    assert not list(_source_records("oasst1", {"path": str(source)}, tmp_path, tmp_path))


def test_local_export_template_requires_explicit_protocol_override():
    config = json.loads((Path(__file__).resolve().parents[1]
                         / "configs/data/paper_sources.example.json").read_text())
    assert any("pinned official" in issue for issue in paper_protocol_deviations(config))


@pytest.mark.parametrize("task,split,field,value", [
    ("gsm8k", "eval", "path", "unrelated/data"),
    ("mmlu", "train", "split", "test"),
    ("tydiqa", "eval", "revision", "da78f23f"),
    ("humaneval", "eval", "files", ["other.parquet"]),
])
def test_strict_tasks_bind_exact_official_inputs(task, split, field, value):
    config = json.loads((Path(__file__).resolve().parents[1]
                         / "configs/data/seven_sources.hf.json").read_text())
    config["tasks"][task][split]["hf"][field] = value
    assert any(f"{task}/{split}" in issue for issue in paper_protocol_deviations(config))
    config["tasks"][task][split] = {"path": "/tmp/arbitrary.jsonl"}
    assert any(f"{task}/{split}" in issue for issue in paper_protocol_deviations(config))


def test_strict_source_rejects_cross_stratum_redistribution():
    config = json.loads((Path(__file__).resolve().parents[1]
                         / "configs/data/seven_sources.hf.json").read_text())
    config["sources"]["flan"]["on_stratum_shortfall"] = "redistribute"
    assert any("stratum quotas must remain fixed" in issue
               for issue in paper_protocol_deviations(config))


@pytest.mark.parametrize("source", ["tulu", "openorca", "oasst1", "codealpaca", "dolly", "wizardlm"])
def test_strict_sources_bind_complete_files_and_partitions(source):
    manifest = Path(__file__).resolve().parents[1] / "configs/data/seven_sources.hf.json"
    config = json.loads(manifest.read_text())
    spec = config["sources"][source]
    if source == "openorca":
        spec["partitions"] = spec["partitions"][:1]
    elif source == "tulu":
        spec["hf"]["files"] = spec["hf"]["files"][:1]
    else:
        spec["hf"]["files"] = ["unrelated-file.parquet"]
    assert any(value.startswith(source + ": complete pinned source")
               for value in paper_protocol_deviations(config))


def test_strict_sources_cannot_relabel_or_override_released_strata():
    manifest = Path(__file__).resolve().parents[1] / "configs/data/seven_sources.hf.json"
    config = json.loads(manifest.read_text())
    config["sources"]["openorca"]["partitions"][0]["stratum"] = "gpt35"
    config["sources"]["tulu"]["stratum_key"] = "id"
    deviations = paper_protocol_deviations(config)
    assert any(value.startswith("openorca: complete pinned source") for value in deviations)
    assert any(value.startswith("tulu: complete pinned source") for value in deviations)
