"""Raw JSONL -> actual tiny transformers -> learned scorer -> adapters -> task metric/cost.

No generated feature/label fixtures, patched loaders, network or constant task metric.
"""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import pytest
import torch

from pcu_select.pipeline.smoke import make_smoke_request

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def complete_run(tmp_path_factory):
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("raw_pipeline")
    config = make_smoke_request(root / "fixtures")
    wd = root / "run"
    subprocess.run([sys.executable, str(ROOT / "scripts/run_pipeline.py"), "--config",
                    str(root / "fixtures/request.json"), "--workdir", str(wd)],
                   cwd=ROOT, check=True, capture_output=True, text=True, timeout=180,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
                        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    return wd, config


def test_raw_to_evaluated_adapters_and_costs(complete_run):
    wd, _ = complete_run
    completed = json.loads((wd / "completed.json").read_text())
    assert completed["runs"] == 2
    rows = [json.loads(line) for line in (wd / "results.jsonl").read_text().splitlines()]
    assert {row["extra"]["family"] for row in rows} == {"lora", "ia3"}
    assert all(row["extra"]["selection_route"] == "pcu" and row["extra"]["support_level"] == "seen" for row in rows)
    support = json.loads((wd / "scorer/support.json").read_text())
    assert len(support["peft_ids"]) == len(support["z_p"]) == 2
    for row in rows:
        assert row["metric_name"] == "exact_match"
        assert 0 <= row["metric"] <= 100 and np.isfinite(row["eval_loss"])
        assert row["extra"]["n_train"] == 4
        output = Path(row["extra"]["target_output_dir"])
        assert (output / "adapter.pt").exists()
        assert len((output / "predictions.jsonl").read_text().splitlines()) == 2
        assert json.loads((output / "training.json").read_text())["steps"] == 2
    report = json.loads((wd / "cost/report.json").read_text())
    assert report["total_wall_time_sec"] > 0
    assert report["total_gpu_hours"] == 0  # CPU is never reported as a CUDA run
    assert report["stages"]["target_train_eval"]["calls"] == 2
    assert all(stage["failed_calls"] == 0 for stage in report["stages"].values())


def test_sample_and_task_gradients_record_causal_pooling_protocol(complete_run):
    from pcu_select.features.cache import GRADIENT_POOLING, FeatureCache

    wd, _ = complete_run
    protocol = json.loads((wd / "features/protocol.json").read_text())
    assert protocol["gradient_pooling"] == GRADIENT_POOLING
    task_paths = list((wd / "task").glob("task_grad_*.npy"))
    assert task_paths
    for path in task_paths:
        metadata = json.loads(path.with_suffix(".json").read_text())
        assert metadata["gradient_pooling"] == GRADIENT_POOLING
        gradients = FeatureCache(wd / "features").read_task_grad_signature(path)
        assert np.isfinite(gradients).all()
        assert np.linalg.norm(gradients) > 0


def test_retained_scorer_and_adapter_reproduce_selection_and_likelihoods(complete_run):
    from pcu_select.data import JsonlPool
    from pcu_select.eval.target_train import load_backbone
    from pcu_select.experiments.prediction_validation import verify_predictions
    from pcu_select.features.cache import FeatureCache
    from pcu_select.features.tokenization import encode_response_lm
    from pcu_select.hi_fidelity.native_peft import attach_peft
    from pcu_select.peft_space.encoder import encode_peft
    from pcu_select.peft_space.schema import load_peft_config
    from pcu_select.peft_space.site_mask import SiteSpace
    from pcu_select.scorer.inference import ScorerInference, InferenceConfig

    wd, config = complete_run
    samples = list(JsonlPool.from_jsonl(wd / "data/gsm8k_eval.jsonl", identity="record"))
    features = FeatureCache(wd / "features").read_features()
    model, tokenizer = load_backbone(config["model"], device="cpu")
    rows = [json.loads(line) for line in (wd / "results.jsonl").read_text().splitlines()]
    for row in rows:
        output = Path(row["extra"]["target_output_dir"])
        checked = verify_predictions("gsm8k", samples, output / "predictions.jsonl")
        assert checked["metric"] == pytest.approx(row["metric"])
        assert checked["eval_loss"] == pytest.approx(row["eval_loss"])
        assert checked["loss_sources"] == {"model_response_log_likelihood": len(samples)}
        assert checked["response_tokens"] > 0
        replay = subprocess.run([sys.executable, str(ROOT / "scripts/recompute_metrics.py"),
            "--task", "gsm8k", "--eval-data", str(wd / "data/gsm8k_eval.jsonl"),
            "--predictions", str(output / "predictions.jsonl")],
            cwd=ROOT, check=True, capture_output=True, text=True, timeout=60)
        assert json.loads(replay.stdout)["metric"] == checked["metric"]
        peft = load_peft_config(wd / "registry" / f"{row['peft']}.yaml")
        handle = attach_peft(model, peft, seed=row["seed"])
        try:
            handle.load_state_dict(torch.load(output / "adapter.pt", weights_only=True))
            model.eval()
            predictions = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
            for item, prediction in zip(samples, predictions):
                enc = encode_response_lm(tokenizer, item.instruction, item.response, max_len=64)
                ids = torch.tensor([enc["input_ids"]])
                with torch.no_grad():
                    logits = model(input_ids=ids).logits[0, :-1].float().log_softmax(-1)
                mask = torch.tensor(enc["response_mask"][1:]).bool()
                values = logits.gather(1, ids[0, 1:, None]).squeeze(1)[mask].numpy()
                np.testing.assert_allclose(values, prediction["response_token_log_probs"], atol=1e-7)
        finally:
            handle.remove()
        selection = Path(row["extra"]["selection_dir"])
        request = json.loads((selection / "request.json").read_text())
        scores = np.load(row["extra"]["scores_file"], allow_pickle=False)
        x = np.stack([features[sid].as_z_x() for sid in scores["sample_ids"]])
        sites = SiteSpace.uniform(n_layers_total=request["config"]["n_layers_total"],
                                  k=request["config"]["n_layers_signature"])
        scorer = ScorerInference(row["extra"]["scorer_checkpoint"], cfg=InferenceConfig(device="cpu"))
        mu, sigma = scorer.score(x, encode_peft(peft, sites)[None],
                                 np.load(wd / "task" / f"z_t_{request['task_id']}.npy")[None])
        np.testing.assert_array_equal(mu, scores["mu"])
        np.testing.assert_array_equal(sigma, scores["sigma"])
        assert set(Path(row["extra"]["selected_file"]).read_text().splitlines()) == set(
            json.loads((output / "training.json").read_text())["selected_ids"])


def test_evaluation_failure_retains_trained_adapter_and_partial_outputs(complete_run, tmp_path):
    from pcu_select.data import JsonlPool
    from pcu_select.eval.target_train import TargetTrainConfig, train_and_eval
    from pcu_select.eval.task_metrics import BuiltinTaskMetric
    from pcu_select.peft_space.schema import load_peft_config
    from pcu_select.types import ValidationSketch

    class InterruptedMetric(BuiltinTaskMetric):
        def __call__(self, model, tokenizer):
            super().__call__(model, tokenizer)
            self.predictions = self.predictions[:1]
            raise RuntimeError("evaluation interrupted")

    wd, config = complete_run
    samples = list(JsonlPool.from_jsonl(wd / "data/pool.jsonl"))[:4]
    heldout = ValidationSketch("eval", list(JsonlPool.from_jsonl(
        wd / "data/gsm8k_eval.jsonl", identity="record")), 0)
    peft = load_peft_config(wd / "registry/L-r8-qv.yaml")
    metric = InterruptedMetric("gsm8k", heldout, max_new_tokens=4, max_len=64)
    with pytest.raises(RuntimeError, match="evaluation interrupted"):
        train_and_eval(samples=samples, peft=peft, eval_set=heldout,
            cfg=TargetTrainConfig(backbone_model=config["model"], device="cpu", dtype="float32",
                max_len=64, max_steps=1, batch_size=2, output_dir=tmp_path), task_metric=metric)
    assert (tmp_path / "adapter.pt").is_file()
    assert json.loads((tmp_path / "training.json").read_text())["status"] == "trained"
    evaluation = json.loads((tmp_path / "evaluation.json").read_text())
    assert evaluation["status"] == "failed" and evaluation["predictions_saved"] == 1
    assert "metric" not in evaluation
    prediction = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert prediction["response_token_count"] > 0
    assert len((tmp_path / "response_likelihoods.jsonl").read_text().splitlines()) == 2


def test_completed_run_retains_launch_source_and_invocation(complete_run):
    wd, _ = complete_run
    launch = json.loads((wd / "launch.json").read_text())
    completed = json.loads((wd / "completed.json").read_text())
    assert launch["argv"][0] == str(ROOT / "scripts/run_pipeline.py")
    assert "--config" in launch["argv"] and "--workdir" in launch["argv"]
    assert launch["cwd"] == str(ROOT)
    assert completed["source_sha256"] == launch["source_sha256"]
    assert completed["versions"] == launch["versions"]
    assert {"src/pcu_select/pipeline/full.py", "scripts/run_pipeline.py", "pyproject.toml",
            "requirements.lock"} <= set(launch["files_sha256"])
    for name, digest in completed["launch_artifacts_sha256"].items():
        assert hashlib.sha256((wd / name).read_bytes()).hexdigest() == digest
    with tarfile.open(wd / "source_snapshot.tar.gz") as archive:
        assert set(archive.getnames()) == set(launch["files_sha256"])
        for name, digest in launch["files_sha256"].items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest
    check = completed["source_check"]
    assert check["changed_since_launch"] == bool(check["added"] or check["removed"] or check["modified"])
    outcome = json.loads((wd / "outcome.json").read_text())
    assert outcome["status"] == "succeeded"
    assert outcome["source_provenance"]["source_sha256"] == launch["source_sha256"]


def test_complete_pipeline_results_use_shared_schema_and_reporter(complete_run, monkeypatch):
    from pcu_select.experiments.results import read_results

    monkeypatch.syspath_prepend(str(ROOT / "scripts/experiments"))
    from report_supplementary import result_frame, aggregate_quality

    wd, config = complete_run
    rows = read_results(wd / "results.jsonl")
    assert len(rows) == 2
    for row in rows:
        assert row.experiment == "PIPELINE" and row.method == "pcu"
        assert row.model == config["model"] and row.budget == .25
        assert row.extra["launch"]["manifest"] == str(wd / "launch.json")
        assert row.extra["selection_route"] == row.method
        assert row.select_gpu_h == row.target_train_gpu_h == row.offline_gpu_h == 0
    frame = result_frame([wd / "results.jsonl"])
    cells, quality = aggregate_quality(frame, baseline="pcu", n_bootstrap=10)
    assert len(cells) == 2 and len(quality) == 1
    assert quality.iloc[0].gap_to_baseline == 0


def test_full_result_costs_charge_selection_once_across_seeds(complete_run, tmp_path, monkeypatch):
    import pcu_select.pipeline.full as full
    from pcu_select.cost.accounting import CostAccountant, CostEvent
    from pcu_select.experiments.results import read_results

    source, original = complete_run
    config = {**original, "seeds": [7, 3]}

    def reuse_offline(*, workdir, **kwargs):
        for name in ("features", "task", "scorer"):
            shutil.copytree(source / name, workdir / name)
        accountant = CostAccountant(workdir / "cost/accounting.jsonl")
        for stage in ("feat", "lo", "hi", "scorer_train"):
            accountant.log(CostEvent(stage, 1., .5))
        return workdir / "scorer/ckpt_b.pt"

    real_apply = full.run_apply

    def select_with_known_cost(**kwargs):
        ids = real_apply(**kwargs)
        CostAccountant(kwargs["workdir"] / "cost/accounting.jsonl").log(
            CostEvent("apply_score", 1., .25))
        return ids

    monkeypatch.setattr(full, "run_offline", reuse_offline)
    monkeypatch.setattr(full, "run_apply", select_with_known_cost)
    full.run_full_pipeline(config, tmp_path / "run")
    rows = read_results(tmp_path / "run/results.jsonl")
    assert len(rows) == 4
    assert sum(row.offline_gpu_h for row in rows) == 2.
    assert sum(row.select_gpu_h for row in rows) == .5
    for first, reused in zip(rows[::2], rows[1::2]):
        assert (first.seed, reused.seed) == (7, 3)
        assert first.select_gpu_h == .25 and reused.select_gpu_h == 0
        assert not first.extra["selection_reused"] and reused.extra["selection_reused"]
        assert first.extra["selected_file"] == reused.extra["selected_file"]


def test_scorer_persists_structural_support_for_deployment(complete_run):
    wd, _ = complete_run
    support = json.loads((wd / "scorer/support.json").read_text())
    trained = pd.read_parquet(wd / "labels/lo_fidelity.parquet")
    assert support["schema_version"] == 1
    assert support["peft_ids"] == sorted(trained.peft_id.unique())
    for peft_id, vector in zip(support["peft_ids"], support["z_p"], strict=True):
        np.testing.assert_array_equal(vector, np.load(wd / "peft" / f"z_p_{peft_id}.npy"))


def test_three_phases_keep_truth_disjoint_and_recompute_ranks(complete_run):
    wd, _ = complete_run
    train = pd.read_parquet(wd / "labels/hi_fidelity.parquet")
    heldout = pd.read_parquet(wd / "labels/hi_eval.parquet")
    queried = pd.read_parquet(wd / "labels/queried_triples.parquet")
    raw = pd.read_parquet(wd / "labels/hi_raw.parquet")
    key = ["sample_id", "peft_id", "task_id"]
    assert len(train) == 20 and len(heldout) == 4
    assert queried.phase.value_counts().to_dict() == {1: 10, 2: 6, 3: 4}
    assert not set(train[key].itertuples(index=False, name=None)) & set(heldout[key].itertuples(index=False, name=None))
    assert not train.duplicated(key).any()
    assert len(raw) == 20 * 2 * 2  # real base/warm x horizon1/4
    assert all(len(ids) == len(set(ids)) == 7 for ids in raw.filler_ids)
    assert all(row.sample_id not in row.filler_ids for row in raw.itertuples())
    for _, group in raw.groupby(key):
        assert len({tuple(ids) for ids in group.filler_ids}) == 1
    bucket = raw.groupby(["peft_id", "task_id", "anchor_idx", "horizon"]).delta_raw
    raw["rank"] = (bucket.rank(method="average") - 1) / (bucket.transform("size") - 1)
    raw["weighted"] = raw["rank"] * raw.horizon.map({1: 0.4, 4: 0.6}) / 2
    expected = raw.groupby(key).weighted.sum().sort_index()
    assert np.allclose(train.set_index(key).u_hi.sort_index(), expected)


def test_preparation_components_are_measured_without_nested_ledger_events(complete_run):
    from pcu_select.features.cache import FeatureCache
    wd, _ = complete_run
    paths = [wd / "features/preparation_costs.json", *sorted((wd / "task").glob("preparation_costs_*.json"))]
    assert len(paths) == 2
    for path in paths:
        report = json.loads(path.read_text())
        assert report["semantic_wall_time_sec"] > 0 and report["gradient_wall_time_sec"] > 0
        assert report["total_wall_time_sec"] == pytest.approx(sum(
            report[f"{part}_wall_time_sec"] for part in ("semantic", "gradient", "overhead")))
        assert report["total_gpu_hours"] == 0
        assert not report["selector_model_reused"] and not report["semantic_model_reused"]
        assert report["semantic_representation"] == "instruction_response_joint_only"
    feature = next(FeatureCache(wd / "features").iter_features())
    assert feature.e_x.instr.size == feature.e_x.resp.size == 0
    assert feature.e_x.joint.size > 0
    events = [json.loads(line) for line in (wd / "cost/accounting.jsonl").read_text().splitlines()]
    assert not {"semantic", "gradient"} & {event["stage"] for event in events}


def test_cli_proxy_stage_writes_every_training_dependency(complete_run, tmp_path):
    wd, _ = complete_run
    shutil.copytree(wd / "features", tmp_path / "features")
    shutil.copytree(wd / "task", tmp_path / "task")
    (tmp_path / "labels").mkdir()
    shutil.copy(wd / "labels/hi_fidelity.parquet", tmp_path / "labels/hi_fidelity.parquet")
    args = [sys.executable, str(ROOT / "scripts/compute_lo_fidelity.py"), "--workdir", str(tmp_path),
        "--n-layers-total", "2", "--n-layers-sig", "2", "--peft-configs"]
    args += [str(p) for p in sorted((wd / "registry").glob("*.yaml"))]
    args += ["--task-sketches", *map(str, (wd / "task/sketches").glob("*.json"))]
    subprocess.run(args, check=True, capture_output=True, text=True)
    assert len(list((tmp_path / "peft").glob("z_p_*.npy"))) == 2
    subprocess.run([sys.executable, str(ROOT / "scripts/train_scorer.py"), "--workdir", str(tmp_path),
        "--device", "cpu", "--epochs-a", "1", "--epochs-b", "1"],
        check=True, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert (tmp_path / "scorer/ckpt_b.pt").exists()
    events = [json.loads(line) for line in (tmp_path / "cost/accounting.jsonl").read_text().splitlines()]
    assert {e["stage"] for e in events} == {"lo", "scorer_train"}


def test_fresh_run_refuses_to_overwrite_results(complete_run):
    from pcu_select.pipeline.full import run_full_pipeline
    wd, config = complete_run
    with pytest.raises(ValueError, match="empty workdir"):
        run_full_pipeline(config, wd)


@pytest.mark.parametrize("field", ["world_size", "gradient_accumulation_steps"])
def test_invalid_target_recipe_fails_before_offline_training(complete_run, tmp_path, field, monkeypatch):
    import pcu_select.pipeline.full as full

    _, original = complete_run
    config = {**original, "target": {**original["target"], field: 0}}

    def must_not_train(**kwargs):
        pytest.fail("invalid target recipe reached expensive offline training")

    monkeypatch.setattr(full, "run_offline", must_not_train)
    with pytest.raises(ValueError, match="must be positive"):
        full.run_full_pipeline(config, tmp_path / "run")
    outcome = json.loads((tmp_path / "run/outcome.json").read_text())
    assert outcome["status"] == "failed"


@pytest.mark.parametrize("setting", [{"budgets": []}, {"seeds": []}, {"seeds": [0, 0]}])
def test_empty_or_duplicate_sweeps_fail_before_expensive_work(tmp_path, setting):
    from pcu_select.pipeline.full import run_full_pipeline
    with pytest.raises(ValueError, match="nonempty list"):
        run_full_pipeline(setting, tmp_path / "run")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("name", ["PRE-l16", "PT-l32"])
def test_prompt_families_train_evaluate_and_save(complete_run, tmp_path, name):
    from pcu_select.data import JsonlPool
    from pcu_select.types import ValidationSketch
    from pcu_select.eval.task_metrics import BuiltinTaskMetric
    from pcu_select.eval.target_train import TargetTrainConfig, train_and_eval
    from pcu_select.experiments.registry import PEFT_REGISTRY
    wd, config = complete_run
    samples = list(JsonlPool.from_jsonl(wd / "data/pool.jsonl"))[:2]
    heldout = ValidationSketch("t", list(JsonlPool.from_jsonl(wd / "data/gsm8k_eval.jsonl")), 0)
    metric = BuiltinTaskMetric("gsm8k", heldout, max_new_tokens=4, max_len=64)
    result = train_and_eval(samples=samples, peft=PEFT_REGISTRY[name].materialize(2),
        eval_set=heldout, cfg=TargetTrainConfig(backbone_model=config["model"], device="cpu",
        dtype="float32", max_len=64, max_steps=2, batch_size=2, output_dir=tmp_path), task_metric=metric)
    assert np.isfinite(result.metric) and result.extra["backend"] == "peft_lib"
    assert (tmp_path / "adapter_config.json").exists()
    assert (tmp_path / "predictions.jsonl").exists()


def test_experiment_runner_uses_builtin_metric_and_candidate_order(complete_run, tmp_path, monkeypatch):
    import argparse
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
    from _common import RunContext, add_common_args, run_cell
    from pcu_select.experiments.registry import MODELS, ModelSpec
    wd, config = complete_run
    clone = tmp_path / "experiment"
    shutil.copytree(wd, clone)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    shutil.copy(wd / "data/gsm8k_eval.jsonl", eval_dir / "gsm8k.jsonl")
    # A subset in reversed order catches cache-order vs candidate-order misalignment.
    pool_path = tmp_path / "subset.jsonl"
    lines = (wd / "data/pool.jsonl").read_text().splitlines()[1:10][::-1]
    pool_path.write_text("\n".join(lines) + "\n")
    monkeypatch.setitem(MODELS, "tiny", ModelSpec("tiny", config["model"], 2, "test", config["model"]))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args(["--workdir", str(clone), "--pool", str(pool_path), "--eval-dir", str(eval_dir),
        "--model", "tiny", "--tasks", "gsm8k", "--device", "cpu", "--max-steps", "1",
        "--target-batch-size", "2", "--max-new-tokens", "4", "--max-len", "64"])
    ctx = RunContext(args, "E1")
    row = run_cell(ctx, method="pcu", peft_name="L-r8-qv", task_name="gsm8k", budget=1.0, seed=0)
    assert row.extra["n_selected"] == 9
    assert row.metric_name == "exact_match" and np.isfinite(row.metric)
    assert row.select_gpu_h == 0 and row.target_train_gpu_h == 0
    payload = json.loads((Path(row.extra["target_output_dir"]) / "training.json").read_text())
    assert set(payload["selected_ids"]) == {s.sample_id for s in ctx.pool}


@pytest.mark.parametrize("task", ["mmlu", "tydiqa"])
def test_other_task_metrics_execute_with_actual_prompt_model(complete_run, task):
    from peft import get_peft_model
    from pcu_select.eval.target_train import load_backbone, prompt_config
    from pcu_select.eval.task_metrics import BuiltinTaskMetric
    from pcu_select.experiments.registry import PEFT_REGISTRY
    from pcu_select.types import Sample, ValidationSketch
    _, config = complete_run
    model, tok = load_backbone(config["model"], device="cpu")
    model = get_peft_model(model, prompt_config(PEFT_REGISTRY["PT-l32"].materialize(2)))
    sample = Sample("eval", "What is 1 plus 2 ?", "A" if task == "mmlu" else "3",
                    language="arabic" if task == "tydiqa" else None,
                    meta={"answers": ["3", "three"]})
    metric = BuiltinTaskMetric(task, ValidationSketch("t", [sample], 0), max_new_tokens=4, max_len=64)
    name, value = metric(model, tok)
    assert name == ("accuracy" if task == "mmlu" else "f1")
    assert np.isfinite(value) and 0 <= value <= 100


def test_e2_reads_real_per_peft_costs_without_assumed_constants(complete_run, tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
    import run_e2
    from pcu_select.baselines.influence import build_peft_gradient_scores
    from pcu_select.experiments.registry import MODELS, ModelSpec, resolve_peft
    from pcu_select.data import JsonlPool, load_sketch
    from pcu_select.eval.target_train import load_backbone
    from pcu_select.types import TaskConfig
    wd, config = complete_run
    clone = tmp_path / "run"
    shutil.copytree(wd, clone)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    shutil.copy(wd / "data/gsm8k_eval.jsonl", eval_dir / "gsm8k.jsonl")
    model, tok = load_backbone(config["model"], device="cpu")
    sketch = load_sketch(clone / "task/sketches/gsm8k_0.json")
    pool = JsonlPool.from_jsonl(clone / "data/pool.jsonl")
    for name in config["pefts"]:
        build_peft_gradient_scores(model=model, tokenizer=tok, pool=pool,
            peft=resolve_peft(name, config["model"]), tasks=[TaskConfig("gsm8k", sketch.task_id, sketch)],
            workdir=clone, warmup_steps=1, d_proj=8, max_len=64)
    monkeypatch.setitem(MODELS, "tiny", ModelSpec("tiny", config["model"], 2, "test", config["model"]))
    monkeypatch.setattr(sys, "argv", ["run_e2.py", "--workdir", str(clone), "--pool", str(clone / "data/pool.jsonl"),
        "--eval-dir", str(eval_dir), "--model", "tiny", "--tasks", "gsm8k", "--device", "cpu",
        "--pefts", *config["pefts"], "--methods", "pcu", "peft_grad", "random", "--seeds", "0", "--selection-only"])
    run_e2.main()
    report = json.loads((clone / "results/E2_cost_model.json").read_text())
    assert report["schema_version"] == 3
    assert report["cost_scope"] == "selection_only"
    assert report["recompute_by_method"] == {"peft_grad": 0.0}
    assert report["per_peft_recompute_gpu_h"] == 0
    assert len((clone / "results/E2.jsonl").read_text().splitlines()) == 6


def test_all_ablation_checkpoints_can_train_and_reload(complete_run, tmp_path):
    from pcu_select.pipeline.offline import run_scorer_training
    from pcu_select.features.cache import FeatureCache
    from pcu_select.scorer.inference import ScorerInference, InferenceConfig
    from pcu_select.types import OfflineConfig, WorkDirLayout
    wd, _ = complete_run
    layout = WorkDirLayout(wd)
    cfg = OfflineConfig(**json.loads((wd / "offline_config.json").read_text()))
    for variant in ("no_zp", "no_zt", "lo_only", "family_onehot", "no_difficulty", "no_activation"):
        ckpt = run_scorer_training(cache=FeatureCache(layout.features), layout=layout, cfg=cfg,
                                   variant=variant, output_dir=tmp_path / variant)
        scorer = ScorerInference(ckpt, cfg=InferenceConfig(device="cpu"))
        assert scorer.model.cfg.variant == variant


def test_e5_prompt_calibration_labels_through_target_evaluation(complete_run, tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
    import build_calib_labels
    import run_e5
    from pcu_select.experiments.registry import MODELS, ModelSpec
    wd, config = complete_run
    clone = tmp_path / "run"
    shutil.copytree(wd, clone)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    shutil.copy(wd / "data/gsm8k_eval.jsonl", eval_dir / "gsm8k.jsonl")
    monkeypatch.setitem(MODELS, "tiny", ModelSpec("tiny", config["model"], 2, "test", config["model"]))
    common = ["--workdir", str(clone), "--pool", str(clone / "data/pool.jsonl"),
              "--model", "tiny", "--tasks", "gsm8k", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", ["build_calib_labels.py", *common,
        "--pefts", "PRE-l16", "PT-l32", "--n-calib", "4"])
    build_calib_labels.main()
    labels = clone / "labels/calib.parquet"
    assert len(pd.read_parquet(labels)) == 8
    import random
    from pcu_select.features.cache import FeatureCache
    expected_order = random.Random(0).sample(FeatureCache(clone / "features").read_sample_id_index(), 4)
    for _, group in pd.read_parquet(labels).groupby(["peft_id", "task_id"]):
        assert group.sample_id.tolist() == expected_order
    metadata = json.loads(labels.with_suffix(".json").read_text())
    assert metadata["anchors"] == ["warm"] and metadata["horizons"] == [1]
    assert metadata["short_update_batch_size"] == 8
    import hashlib
    assert metadata["labels_sha256"] == hashlib.sha256(labels.read_bytes()).hexdigest()
    assert len(metadata["costs"]["labels"]) == 8
    assert all(row["wall_time_sec"] > 0 and row["gpu_hours"] == 0
               for row in metadata["costs"]["labels"])
    from pcu_select.baselines.influence import build_less_scores
    from pcu_select.data import JsonlPool, load_sketch
    from pcu_select.eval.target_train import load_backbone
    from pcu_select.experiments import resolve_peft
    from pcu_select.types import TaskConfig
    backbone, tokenizer = load_backbone(config["model"], device="cpu")
    sketch = load_sketch(clone / "task/sketches/gsm8k_0.json")
    for name in ("PRE-l16", "PT-l32"):
        build_less_scores(model=backbone, tokenizer=tokenizer,
            pool=JsonlPool.from_jsonl(clone / "data/pool.jsonl"), peft=resolve_peft(name, "tiny"),
            tasks=[TaskConfig("gsm8k", sketch.task_id, sketch)], workdir=clone,
            warmup_steps=2, checkpoint_steps=[1, 2], batch_size=2, d_proj=8, max_len=64)
    monkeypatch.setattr(sys, "argv", ["run_e5.py", *common, "--eval-dir", str(eval_dir),
        "--test-pefts", "PRE-l16", "PT-l32", "--calib-labels", str(labels), "--calib-sizes", "4",
        "--seeds", "0", "--budgets", "0.25", "--max-steps", "1", "--target-batch-size", "2",
        "--max-new-tokens", "4", "--max-len", "64", "--gradient-accumulation-steps", "1"])
    run_e5.main()
    rows = [json.loads(s) for s in (clone / "results/E5.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    assert {r["method"] for r in rows} == {"pcu_zeroshot", "pcu_cal4", "random", "rds_plus", "grad_sim", "less"}
    assert all(r["metric_name"] == "exact_match" and 0 <= r["metric"] <= 100 for r in rows)
    assert all(r["extra"]["selection_cost_complete"] and r["select_gpu_h"] == 0
               for r in rows if r["method"] == "pcu_cal4")
    assert len(list((clone / "calibration").glob("*.pt"))) == 2
