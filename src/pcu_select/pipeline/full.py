"""Fresh-workdir execution from raw JSONL to saved adapters, metrics and measured costs."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from pcu_select.cost.accounting import CostAccountant, CostEvent, write_cost_report
from pcu_select.data import JsonlPool, build_sketch, load_sketch
from pcu_select.data.prepare import prepare_jsonl
from pcu_select.eval.task_metrics import build_task_metric
from pcu_select.eval.target_train import TargetTrainConfig, load_backbone, train_and_eval
from pcu_select.experiments.registry import PEFT_REGISTRY
from pcu_select.experiments.results import ResultRow, write_result
from pcu_select.hi_fidelity.native_peft import SUPPORTED_FAMILIES
from pcu_select.peft_space.schema import BackboneShape, dump_peft_config
from pcu_select.pipeline.apply import run_apply
from pcu_select.pipeline.offline import run_offline
from pcu_select.pipeline.data import data_path, prepare_pipeline_data
from pcu_select.pipeline.provenance import complete_source_provenance, launch_scope
from pcu_select.selection.budget import resolve_budget
from pcu_select.types import ApplyConfig, OfflineConfig, TaskConfig, ValidationSketch


def run_full_pipeline(config: dict, workdir: Path) -> Path:
    started = time.perf_counter()
    workdir = Path(workdir).resolve()
    if workdir.exists() and any(workdir.iterdir()):
        raise ValueError("full pipeline requires an empty workdir; use a new directory for each run")
    budgets = config.get("budgets", [0.1])
    seeds = config.get("seeds", [0])
    if not isinstance(budgets, list) or not budgets or len({json.dumps(b) for b in budgets}) != len(budgets):
        raise ValueError("budgets must be a nonempty list of unique selection budgets")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be a nonempty list of unique nonnegative integers")
    arguments = {"config": config, "workdir": workdir}
    if "data" in config:
        try:
            manifest_bytes = data_path(config["data"]["manifest"]).read_bytes()
            arguments["planned_tasks"] = list(json.loads(manifest_bytes)["tasks"])
            arguments["data_manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        except (OSError, ValueError, KeyError):
            # Preparation will raise inside launch_scope, retaining the failed request.
            pass
    with launch_scope(workdir, entrypoint=__file__, arguments=arguments, at_root=True):
        return _run_full_pipeline(config, workdir, started=started)


def _run_full_pipeline(config: dict, workdir: Path, *, started: float) -> Path:
    from transformers import AutoConfig

    launch = json.loads((workdir / "launch.json").read_text())
    budgets, seeds = config.get("budgets", [0.1]), config.get("seeds", [0])
    data_started, data_cpu_started = time.perf_counter(), time.process_time()
    config = prepare_pipeline_data(config)
    declared_manifest = launch["command"]["arguments"].get("data_manifest_sha256")
    if declared_manifest and config["prepared_data"]["manifest_sha256"] != declared_manifest:
        raise ValueError("data manifest changed after the pipeline plan was recorded")
    data_wall, data_cpu = time.perf_counter() - data_started, time.process_time() - data_cpu_started
    # Reject missing inputs before loading a model; retain the failed launch.
    for path in [config["pool"]["path"], *(t.get(k) for t in config["tasks"] for k in ("train", "eval"))]:
        if not path or not Path(path).is_file():
            raise ValueError(f"missing pipeline data input: {path!r}")
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "request.json").write_text(json.dumps(config, indent=2))
    if config.get("prepared_data"):
        provenance = Path(config["prepared_data"]["directory"]) / "provenance.json"
        (workdir / "data_provenance.json").write_bytes(provenance.read_bytes())
    model_id = config["model"]
    model_config = AutoConfig.from_pretrained(model_id)
    offline = dict(config.get("offline", {}))
    offline.update(selector_model=model_id, backbone_model=model_id,
                   n_layers_total=model_config.num_hidden_layers)
    offline.setdefault("n_layers_signature", min(8, model_config.num_hidden_layers))
    cfg = OfflineConfig(**offline)
    accountant = CostAccountant(workdir / "cost" / "accounting.jsonl", device=cfg.device)
    if config.get("prepared_data"):
        accountant.log(CostEvent(stage="data_snapshot_prepare", wall_time_sec=data_wall,
            cpu_time_sec=data_cpu, gpu_hours=0.0, device="cpu",
            n_samples=config["prepared_data"]["pool_rows"],
            extra={"scope": "build or verify the configured seven-source snapshot before model loading"}))
    with CostAccountant(accountant.path).stage("data_prepare"):
        pool_spec = config["pool"]
        pool_path = prepare_jsonl(Path(pool_spec["path"]), workdir / "data" / "pool.jsonl",
                                  pool_spec.get("format", "pool"))
        pool = JsonlPool.from_jsonl(pool_path)
        for budget in budgets:
            resolve_budget(budget, len(pool))
        tasks, eval_sets = [], {}
        for task_spec in config["tasks"]:
            name = task_spec["name"]
            if name in eval_sets:
                raise ValueError(f"duplicate task {name}")
            train_path = prepare_jsonl(Path(task_spec["train"]), workdir / "data" / f"{name}_train.jsonl", name)
            eval_path = prepare_jsonl(Path(task_spec["eval"]), workdir / "data" / f"{name}_eval.jsonl",
                                      name, identity="record")
            train = list(JsonlPool.from_jsonl(train_path))
            heldout = list(JsonlPool.from_jsonl(eval_path, identity="record"))
            training_prompts = {s.instruction for s in list(pool) + train}
            if any(s.instruction in training_prompts for s in heldout):
                raise ValueError(f"{name}: held-out evaluation overlaps candidate/sketch source")
            sketch = (load_sketch(task_spec["sketch"]) if task_spec.get("sketch") else
                      build_sketch(train, task_name=name, n=task_spec.get("sketch_size", 32),
                                   seed=cfg.global_seed))
            if not sketch.samples:
                raise ValueError("task sketch cannot be empty")
            if {s.instruction for s in sketch.samples} & {s.instruction for s in heldout}:
                raise ValueError(f"{name}: supplied sketch overlaps held-out evaluation")
            tasks.append(TaskConfig(name=name, task_id=sketch.task_id, sketch=sketch))
            eval_sets[name] = ValidationSketch(sketch.task_id, heldout, cfg.global_seed)
        if not tasks:
            raise ValueError("at least one task is required")
    evaluation = {"max_len": cfg.max_len, **config.get("evaluation", {})}
    metrics = {t.name: build_task_metric(task_name=t.name, eval_set=eval_sets[t.name],
                args=SimpleNamespace(**evaluation)) for t in tasks}
    names = config.get("pefts", ["L-r8-qv", "IA3-attnmlp"])
    if not names or len(set(names)) != len(names):
        raise ValueError("PEFT names must be nonempty and unique")
    shape = BackboneShape.from_config(model_config)
    pefts = [PEFT_REGISTRY[name].materialize(cfg.n_layers_total, shape=shape) for name in names]
    target_names = config.get("target_pefts", names)
    if not target_names or len(set(target_names)) != len(target_names):
        raise ValueError("target PEFT names must be nonempty and unique")
    target_pefts = [PEFT_REGISTRY[name].materialize(cfg.n_layers_total, shape=shape)
                    for name in target_names]
    registry = workdir / "registry"
    registry.mkdir()
    for name, peft in zip(names, pefts):
        dump_peft_config(peft, registry / f"{name}.yaml")
    for name, peft in zip(target_names, target_pefts):
        dump_peft_config(peft, registry / f"{name}.yaml")
    target_cfg = dict(config.get("target", {}))
    target_cfg.update(backbone_model=model_id, device=cfg.device)
    target_cfg.setdefault("max_len", cfg.max_len)
    target_recipe = TargetTrainConfig(**target_cfg)
    if min(target_recipe.max_steps, target_recipe.batch_size,
           target_recipe.gradient_accumulation_steps, target_recipe.world_size) <= 0:
        raise ValueError("target max_steps, batch_size, gradient_accumulation_steps and world_size "
                         "must be positive")
    ckpt = run_offline(meta_pool=pool, peft_space=pefts, tasks=tasks, cfg=cfg, workdir=workdir)
    offline_gpu_h = sum(event.gpu_hours for event in accountant.read_events()
                       if event.stage in {"feat", "lo", "hi", "scorer_train"})
    run_count = len(tasks) * len(target_pefts) * len(budgets) * len(seeds)
    apply_options = dict(config.get("apply", {}))
    apply_options.update(device=cfg.device, n_layers_total=cfg.n_layers_total,
                         n_layers_signature=cfg.n_layers_signature)
    apply_cfg = ApplyConfig(**apply_options)
    results = []
    model, tokenizer = None, None
    with accountant.stage("target_load"):
        if any(p.family in SUPPORTED_FAMILIES for p in target_pefts):
            model, tokenizer = load_backbone(model_id, device=cfg.device, dtype=target_recipe.dtype,
                                            attn_implementation=target_recipe.attn_implementation)
    for task in tasks:
        for name, peft in zip(target_names, target_pefts):
            for budget in budgets:
                details: dict = {}
                before_selection = len(accountant.read_events())
                selected = run_apply(candidate_pool=pool, peft_target=peft, task_target=task,
                    budget=budget, scorer_ckpt=ckpt, cfg=apply_cfg,
                    workdir=workdir, scores_out=details,
                    calibration_ckpt=config.get("calibration_checkpoints", {}).get(name, {}).get(task.name),
                    fallback_workdir=config.get("fallback_workdir"))
                selection_costs = accountant.read_events()[before_selection:]
                select_gpu_h = sum(event.gpu_hours for event in selection_costs)
                select_sec = sum(event.wall_time_sec for event in selection_costs)
                for seed_index, seed in enumerate(seeds):
                    output = workdir / "targets" / f"{task.name}_{name}_b{budget}_s{seed}"
                    train_cfg = TargetTrainConfig(**{**target_cfg, "seed": seed, "output_dir": output})
                    with accountant.stage("target_train_eval", peft_id=peft.peft_id,
                                          task_id=task.task_id, n_samples=len(selected)) as cost_meta:
                        result = train_and_eval(samples=pool.take(selected), peft=peft,
                            eval_set=eval_sets[task.name], cfg=train_cfg, model=model,
                            tokenizer=tokenizer, task_metric=metrics[task.name])
                        cost_meta["gpu_phase_hours"] = {"training": result.extra["training_gpu_hours"],
                            "evaluation": result.extra["evaluation_gpu_hours"]}
                        cost_meta["extra"] = {"gpu_phase_allocations": {
                            "training": train_cfg.world_size if cfg.device.startswith("cuda") else 0,
                            "evaluation": 1 if cfg.device.startswith("cuda") else 0}}
                    row = ResultRow(experiment="PIPELINE", method=details["route"],
                        task=task.name, peft=name, model=model_id, seed=seed,
                        budget=(budget if isinstance(budget, float) and budget <= 1
                                else len(selected) / len(pool)),
                        metric_name=result.metric_name, metric=result.metric, eval_loss=result.eval_loss,
                        select_gpu_h=select_gpu_h if seed_index == 0 else 0.0,
                        target_train_gpu_h=accountant.read_events()[-1].gpu_hours,
                        offline_gpu_h=offline_gpu_h / run_count,
                        extra={**result.extra, "n_train": result.n_train, "n_selected": len(selected),
                                    "train_wall_sec": result.train_wall_sec,
                                    "target_output_dir": str(output), "budget_request": budget,
                                    "select_wall_sec": select_sec if seed_index == 0 else 0.0,
                                    "selection_reused": seed_index > 0,
                                    "offline_cost_allocation": "equal share across this pipeline's target runs",
                                    "selection_dir": str(details["output_dir"]),
                                    "selected_file": str(details["output_dir"] / "selected.txt"),
                                    "scores_file": str(details["output_dir"] / "scores.npz"),
                                    "scorer_checkpoint": str(ckpt) if details["route"] != "less" else None,
                                    "selection_route": details["route"],
                                    "support_level": details["support_level"],
                                    "selection_prerequisite_costs": details["prerequisite_costs"]})
                    write_result(workdir / "results.jsonl", row)
                    results.append(row)
    report = write_cost_report(workdir, required_stages={"data_prepare", "feat", "lo", "hi",
        "scorer_train", "apply_score", "apply_select", "target_load", "target_train_eval"})
    timing = json.loads(report.read_text())
    timing["pipeline_wall_time_sec"] = time.perf_counter() - started
    timing["unattributed_wall_time_sec"] = max(0, timing["pipeline_wall_time_sec"] - timing["total_wall_time_sec"])
    timing["pipeline_timing_scope"] = "runner entry through cost report; excludes interpreter imports and smoke fixture creation"
    report.write_text(json.dumps(timing, indent=2, allow_nan=False))
    source_provenance = complete_source_provenance(workdir, launch)
    (workdir / "completed.json").write_text(json.dumps({"status": "complete", "runs": len(results),
        "cost_report": str(report), "versions": launch["versions"], **source_provenance,
        "pipeline_wall_time_sec": timing["pipeline_wall_time_sec"],
        "backbone_revision": getattr(model_config, "_commit_hash", None),
        "prepared_data": config.get("prepared_data")}, indent=2))
    return report
