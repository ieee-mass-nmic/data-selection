"""Measured PEFT gradient baselines and checksum-verified LESS score imports.

LESS averages sketch influence over Adam-preconditioned warmup checkpoints.
The peft_grad control uses ordinary gradients at a single warm checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pcu_select.cost.accounting import CostAccountant
from pcu_select.eval.target_train import _attach_native, _batch_loss, _collate
from pcu_select.hi_fidelity.short_update import _build_optimizer
from pcu_select.utils.seeding import stable_hash


def score_path(workdir, method, peft_id, task_id):
    return Path(workdir) / "baselines" / method / peft_id / task_id


def load_influence(workdir, method, peft_id, task_id, sample_ids):
    root = score_path(workdir, method, peft_id, task_id)
    metadata = json.loads((root / "metadata.json").read_text())
    if metadata["method"] != method or metadata["peft_id"] != peft_id or metadata["task_id"] != task_id:
        raise ValueError("baseline metadata does not match requested condition")
    data = root / "scores.parquet"
    if metadata.get("scores_sha256") != hashlib.sha256(data.read_bytes()).hexdigest():
        raise ValueError("baseline score checksum mismatch")
    df = pd.read_parquet(data)
    if df.sample_id.duplicated().any() or set(df.sample_id) != set(sample_ids):
        raise ValueError("baseline scores must cover exactly the requested candidate pool")
    scores = df.set_index("sample_id").loc[sample_ids, "score"].to_numpy(dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite influence scores")
    for name in ("gpu_hours", "wall_time_sec"):
        if name not in metadata or not np.isfinite(metadata[name]) or metadata[name] < 0:
            raise ValueError(f"baseline requires measured {name}")
    if method == "less" and not all(metadata.get(k) for k in ("source_revision", "command")):
        raise ValueError("LESS artifacts require source_revision and the actual generating command")
    component_names = ("datastore_gpu_hours", "datastore_wall_time_sec",
                       "query_gpu_hours", "query_wall_time_sec")
    if any(name in metadata for name in component_names):
        if any(name not in metadata or not np.isfinite(metadata[name]) or metadata[name] < 0
               for name in component_names):
            raise ValueError("influence cost components must be complete, finite, and nonnegative")
        for unit in ("gpu_hours", "wall_time_sec"):
            if not np.isclose(metadata[unit], metadata[f"datastore_{unit}"] + metadata[f"query_{unit}"]):
                raise ValueError("influence cost total does not match datastore plus query")
    return scores, metadata


def build_peft_gradient_scores(*, model, tokenizer, pool, peft, tasks, workdir,
                               device="cpu", max_len=1024, d_proj=256, warmup_steps=20, seed=0):
    if warmup_steps < 1 or d_proj < 1:
        raise ValueError("gradient baseline requires positive warmup steps and projection dimension")
    samples = list(pool)
    accountant = CostAccountant(Path(workdir) / "cost/accounting.jsonl", device=device)
    trainable = _attach_native(model, peft, seed)
    rng = np.random.default_rng(seed)
    maps = [(rng.integers(0, d_proj, size=p.numel()),
             rng.choice(np.array([-1., 1.], dtype=np.float32), size=p.numel())) for p in trainable.params]
    try:
        with accountant.stage("baseline_recompute", peft_id=peft.peft_id, n_samples=len(samples)):
            optimizer = _build_optimizer(trainable.params, peft.recipe)
            model.train()
            order = rng.permutation(len(samples))
            for step in range(warmup_steps):
                ids, attn, masks = _collate(tokenizer, [samples[order[step % len(samples)]]], max_len, device)
                optimizer.zero_grad(set_to_none=True)
                loss = _batch_loss(model, ids, attn, masks)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite gradient-baseline warmup loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable.params, peft.recipe.grad_clip)
                optimizer.step()
            model.eval()

            def gradient(sample):
                model.zero_grad(set_to_none=True)
                ids, attn, masks = _collate(tokenizer, [sample], max_len, device)
                loss = _batch_loss(model, ids, attn, masks)
                loss.backward()
                projected = np.zeros(d_proj, dtype=np.float32)
                for param, (buckets, signs) in zip(trainable.params, maps):
                    if param.grad is not None:
                        values = param.grad.detach().float().cpu().numpy().reshape(-1)
                        projected += np.bincount(buckets, weights=values * signs, minlength=d_proj)
                return projected / max(np.linalg.norm(projected), 1e-8)

            root = Path(workdir) / "baselines" / "peft_grad" / peft.peft_id
            root.mkdir(parents=True, exist_ok=True)
            matrix = np.lib.format.open_memmap(root / "gradients.npy", mode="w+", dtype=np.float32,
                                               shape=(len(samples), d_proj))
            for i, sample in enumerate(samples):
                matrix[i] = gradient(sample)
            matrix.flush()
            outputs = []
            for task in tasks:
                query = np.stack([gradient(s) for s in task.sketch.samples]).mean(0)
                query /= max(np.linalg.norm(query), 1e-8)
                dest = score_path(workdir, "peft_grad", peft.peft_id, task.task_id)
                dest.mkdir(parents=True, exist_ok=True)
                file = dest / "scores.parquet"
                pd.DataFrame({"sample_id": [s.sample_id for s in samples], "score": matrix @ query}).to_parquet(file, index=False)
                outputs.append((task, file))
        event = accountant.read_events()[-1]
        for task, file in outputs:
            metadata = {"method": "peft_grad", "peft_id": peft.peft_id, "task_id": task.task_id,
                "gpu_hours": event.gpu_hours, "wall_time_sec": event.wall_time_sec,
                "cost_scope": "one PEFT datastore plus all requested task queries",
                "cost_group": stable_hash([peft.peft_id, [t.task_id for t in tasks], seed]),
                "task_count": len(tasks), "device": device, "warmup_steps": warmup_steps,
                "projection": "CountSketch", "d_proj": d_proj, "seed": seed,
                "scores_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            file.with_name("metadata.json").write_text(json.dumps(metadata, indent=2))
    finally:
        trainable.detach()


def _project_gradient(params, maps, d_proj, optimizer=None):
    """CountSketch of gradients, optionally with LESS's Adam update direction.

    Adam uses the frozen checkpoint moments and a hypothetical one-example
    update, (beta1*m + (1-beta1)*g) / sqrt(beta2*v + (1-beta2)*g² + eps).
    It does not mutate the optimizer state or include decoupled weight decay.
    """
    projected = np.zeros(d_proj, dtype=np.float32)
    group = optimizer.param_groups[0] if optimizer is not None else None
    for param, (buckets, signs) in zip(params, maps):
        if param.grad is None:
            continue
        values = param.grad.detach().float()
        if not torch.isfinite(values).all():
            raise FloatingPointError("non-finite parameter gradient")
        if optimizer is not None:
            state = optimizer.state[param]
            beta1, beta2 = group["betas"]
            avg = state.get("exp_avg", torch.zeros_like(values)).float()
            avg_sq = state.get("exp_avg_sq", torch.zeros_like(values)).float()
            values = (beta1 * avg + (1 - beta1) * values) / torch.sqrt(
                beta2 * avg_sq + (1 - beta2) * values.square() + group["eps"])
        values = values.cpu().numpy().reshape(-1)
        projected += np.bincount(buckets, weights=values * signs, minlength=d_proj)
    norm = np.linalg.norm(projected)
    if not np.isfinite(norm):
        raise FloatingPointError("non-finite projected gradient")
    return projected / max(norm, 1e-8)


def _checkpoint_schedule(warmup_steps, checkpoint_steps, checkpoint_weights):
    if warmup_steps < 1:
        raise ValueError("warmup_steps must be positive")
    steps = (list(checkpoint_steps) if checkpoint_steps is not None else
             sorted(set(max(1, warmup_steps * i // 4) for i in range(1, 5))))
    if not steps or steps != sorted(set(steps)) or steps[0] < 1 or steps[-1] != warmup_steps:
        raise ValueError("checkpoints must be increasing, positive, and end at warmup_steps")
    weights = np.asarray(checkpoint_weights if checkpoint_weights is not None
                         else [1.0] * len(steps), dtype=np.float64)
    if (weights.shape != (len(steps),) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("checkpoint_weights must match checkpoints and be finite nonnegative weights")
    return steps, weights / weights.sum()


def build_less_scores(*, model, tokenizer, pool, peft, tasks, workdir,
                      device="cpu", max_len=1024, d_proj=256, warmup_steps=200,
                      checkpoint_steps=None, checkpoint_weights=None, batch_size=16,
                      seed=0, query_gradient="sgd", reuse_datastore=True,
                      command=None, source_revision=None):
    """Build/reuse a per-PEFT LESS datastore and score each validation sketch.

    Candidate directions follow LESS's Adam preconditioning; validation queries
    use ordinary gradients by default, matching the public LESS implementation.
    Each checkpoint contributes the mean cosine over the task sketch. Checkpoints,
    projected candidate gradients, and measured datastore costs are persisted so
    adding a task requires only its sketch gradients and matrix-vector products.
    """
    import uuid
    from dataclasses import asdict
    from pcu_select.hi_fidelity.native_peft import SUPPORTED_FAMILIES

    if d_proj < 1 or batch_size < 1 or max_len < 2:
        raise ValueError("d_proj/batch_size must be positive and max_len must be at least 2")
    if peft.recipe.optimizer != "adamw":
        raise ValueError("LESS requires an AdamW warmup recipe")
    if query_gradient not in {"sgd", "adam"}:
        raise ValueError("query_gradient must be sgd or adam")
    samples, tasks = list(pool), list(tasks)
    if not samples or not tasks or any(not task.sketch.samples for task in tasks):
        raise ValueError("LESS requires a non-empty candidate pool and non-empty task sketches")
    sample_ids = [sample.sample_id for sample in samples]
    if len(set(sample_ids)) != len(sample_ids) or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("candidate sample IDs and requested task IDs must be unique")
    steps, weights = _checkpoint_schedule(warmup_steps, checkpoint_steps, checkpoint_weights)
    root = Path(workdir) / "baselines" / "less" / peft.peft_id / "datastore"
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    from pcu_select.hi_fidelity import native_peft
    from pcu_select.eval import target_train
    protocol = {
        "implementation_sha256": {
            "influence": _file_sha256(Path(__file__)),
            "native_peft": _file_sha256(Path(native_peft.__file__)),
            "target_train": _file_sha256(Path(target_train.__file__)),
        },
        "schema_version": 1, "peft": asdict(peft), "seed": seed, "warmup_steps": warmup_steps,
        "checkpoint_steps": steps, "batch_size": batch_size, "max_len": max_len,
        "projection": "CountSketch", "d_proj": d_proj,
        "pool_hash": stable_hash([(s.sample_id, s.instruction, s.response) for s in samples]),
        "model_config": model.config.to_dict(),
    }
    protocol_id = stable_hash(protocol)
    manifest = None
    if reuse_datastore and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["protocol_id"] != protocol_id:
            raise ValueError("LESS datastore protocol differs; use --rebuild-datastore or a new workdir")
        for name, checksum in manifest["files"].items():
            if _file_sha256(root / name) != checksum:
                raise ValueError(f"LESS datastore checksum mismatch: {name}")
    accountant = CostAccountant(Path(workdir) / "cost/accounting.jsonl", device=device)
    run_id = uuid.uuid4().hex
    original_training = model.training
    original_flags = [(p, p.requires_grad) for p in model.parameters()]
    torch.manual_seed(seed)
    trainable = None
    try:
        if peft.family in SUPPORTED_FAMILIES:
            trainable = _attach_native(model, peft, seed)
            active_model, params = trainable.model, trainable.params
        else:
            from peft import get_peft_model
            from pcu_select.eval.target_train import prompt_config
            active_model = get_peft_model(model, prompt_config(peft))
            params = [p for p in active_model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("LESS target PEFT has no trainable parameters")
        rng = np.random.default_rng(seed)
        maps = [(rng.integers(0, d_proj, size=p.numel()),
                 rng.choice(np.array([-1., 1.], dtype=np.float32), size=p.numel())) for p in params]
        optimizer = _build_optimizer(params, peft.recipe)

        def gradient(sample, use_adam=False):
            active_model.zero_grad(set_to_none=True)
            ids, attn, masks = _collate(tokenizer, [sample], max_len, device)
            loss = _batch_loss(active_model, ids, attn, masks)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite LESS sample loss")
            loss.backward()
            return _project_gradient(params, maps, d_proj, optimizer if use_adam else None)

        if manifest is None:
            # Fixed projection randomness is separate from the warmup data order.
            warm_rng = np.random.default_rng(seed)
            order = warm_rng.permutation(len(samples))
            cursor = 0
            previous = 0
            files = {}
            for step in steps:
                with accountant.stage("baseline_recompute", peft_id=peft.peft_id,
                                      n_samples=len(samples)) as meta:
                    meta["extra"] = {"method": "less", "run_id": run_id, "checkpoint": step}
                    active_model.train()
                    for _ in range(previous, step):
                        batch = []
                        for _ in range(batch_size):
                            if cursor == len(order):
                                order, cursor = warm_rng.permutation(len(samples)), 0
                            batch.append(samples[order[cursor]])
                            cursor += 1
                        ids, attn, masks = _collate(tokenizer, batch, max_len, device)
                        optimizer.zero_grad(set_to_none=True)
                        loss = _batch_loss(active_model, ids, attn, masks)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite LESS warmup loss")
                        loss.backward()
                        if peft.recipe.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(params, peft.recipe.grad_clip)
                        optimizer.step()
                    checkpoint = root / f"checkpoint-{step}.pt"
                    torch.save({"params": [p.detach().cpu().clone() for p in params],
                                "optimizer": optimizer.state_dict(), "step": step}, checkpoint)
                    active_model.eval()
                    matrix_path = root / f"gradients-{step}.npy"
                    matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32,
                                                      shape=(len(samples), d_proj))
                    for i, sample in enumerate(samples):
                        matrix[i] = gradient(sample, use_adam=True)
                    matrix.flush()
                    del matrix
                    for path in (checkpoint, matrix_path):
                        files[path.name] = _file_sha256(path)
                previous = step
            events = [e for e in accountant.read_events()
                      if e.extra.get("run_id") == run_id and e.stage == "baseline_recompute"]
            manifest = {"protocol_id": protocol_id, "protocol": protocol, "files": files,
                        "sample_ids": sample_ids, "cost_group": f"less:{peft.peft_id}:{run_id}",
                        "gpu_hours": sum(e.gpu_hours for e in events),
                        "wall_time_sec": sum(e.wall_time_sec for e in events),
                        "device": device}
            manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False))
        for task in tasks:
            with accountant.stage("baseline_query", peft_id=peft.peft_id,
                                  task_id=task.task_id, n_samples=len(task.sketch.samples)) as meta:
                meta["extra"] = {"method": "less", "run_id": run_id}
                scores = np.zeros(len(samples), dtype=np.float32)
                active_model.eval()
                for step, weight in zip(steps, weights):
                    checkpoint = torch.load(root / f"checkpoint-{step}.pt", map_location=device,
                                            weights_only=True)
                    with torch.no_grad():
                        for param, value in zip(params, checkpoint["params"]):
                            param.copy_(value)
                    optimizer.load_state_dict(checkpoint["optimizer"])
                    query = np.stack([gradient(s, use_adam=query_gradient == "adam")
                                      for s in task.sketch.samples]).mean(0)
                    matrix = np.load(root / f"gradients-{step}.npy", mmap_mode="r")
                    scores += weight * (matrix @ query)
                    del matrix
                dest = score_path(workdir, "less", peft.peft_id, task.task_id)
                dest.mkdir(parents=True, exist_ok=True)
                file = dest / "scores.parquet"
                pd.DataFrame({"sample_id": sample_ids, "score": scores}).to_parquet(file, index=False)
            query_event = next(e for e in reversed(accountant.read_events())
                               if e.extra.get("run_id") == run_id and e.task_id == task.task_id)
            metadata = {
                "method": "less", "peft_id": peft.peft_id, "task_id": task.task_id,
                "implementation": "pcu_select.baselines.influence.build_less_scores",
                "source_revision": source_revision or _file_sha256(Path(__file__)),
                "command": command or "pcu_select.baselines.influence.build_less_scores (Python API)",
                "source_reference": "https://github.com/princeton-nlp/LESS",
                "gpu_hours": manifest["gpu_hours"] + query_event.gpu_hours,
                "wall_time_sec": manifest["wall_time_sec"] + query_event.wall_time_sec,
                "datastore_gpu_hours": manifest["gpu_hours"],
                "datastore_wall_time_sec": manifest["wall_time_sec"],
                "query_gpu_hours": query_event.gpu_hours,
                "query_wall_time_sec": query_event.wall_time_sec,
                "cost_scope": "shared per-PEFT datastore plus this task query",
                "cost_group": manifest["cost_group"], "device": device,
                "datastore_device": manifest["device"],
                "checkpoint_steps": steps, "checkpoint_weights": weights.tolist(),
                "candidate_gradient": "adam", "query_gradient": query_gradient,
                "query_reduction": "mean cosine over sketch examples",
                "warmup_steps": warmup_steps, "batch_size": batch_size, "max_len": max_len,
                "projection": "CountSketch", "d_proj": d_proj, "seed": seed,
                "protocol_id": protocol_id, "scores_sha256": _file_sha256(file),
            }
            file.with_name("metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    finally:
        if trainable is not None:
            trainable.detach()
        for param, flag in original_flags:
            param.requires_grad_(flag)
        model.zero_grad(set_to_none=True)
        model.train(original_training)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
