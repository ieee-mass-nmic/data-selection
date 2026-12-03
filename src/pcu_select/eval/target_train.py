"""Train a PEFT on a selected subset and evaluate it (design §1.7, §7).

This is the "target training" half of every performance experiment: given the
`SampleID`s a method selected, fine-tune the *target* PEFT on those samples (and
nothing else) under a fixed recipe, then measure downstream quality. Because the
recipe, step budget and eval are identical across methods, the only variable is
the subset — exactly the compute-matched comparison the design demands.

Backends:
  - native (lora / ia3 / adapter / ln / bitfit): reuse `hi_fidelity.native_peft`,
    which attaches the target trainable parameters. A preloaded
    backbone can be reused across many calls (`detach` restores it in place).
  - peft-library (prefix / ptuning): built with the `peft` package on a freshly
    loaded backbone for prompt/KV injection.

Downstream metric:
  - `eval_loss`: mean response-LM loss on a held-out eval set, logged as an
    auxiliary diagnostic.
  - `metric`: the task-native score (EM / pass@k / F1 / accuracy / judge score).
    Callers must pass a `task_metric(model, tokenizer)` callback, typically a
    thin wrapper around the task's evaluator. `eval_loss` is never used as a
    replacement for the primary metric.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from contextlib import nullcontext
from pathlib import Path
import json
import math
import tempfile
from typing import Any, Callable, cast

import numpy as np
import torch

from pcu_select.features.stats import response_lm_loss
from pcu_select.features.tokenization import encode_response_lm
from pcu_select.hi_fidelity.native_peft import SUPPORTED_FAMILIES, attach_peft
from pcu_select.types import PEFTConfig, PEFTRecipe, Sample, ValidationSketch
from pcu_select.utils import get_logger

TaskMetricValue = float | tuple[str, float]
TaskMetric = Callable[[Any, Any], TaskMetricValue]


@dataclass
class TargetTrainConfig:
    backbone_model: str = "meta-llama/Llama-2-7b-hf"
    device: str = "cuda"
    dtype: str = "bfloat16"
    max_len: int = 1024
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = False
    world_size: int = 1
    attn_implementation: str | None = None
    length_bucketing: bool = True
    max_steps: int = 1000
    grad_clip: float = 1.0
    seed: int = 0
    log_every: int = 100
    output_dir: Path | None = None


@dataclass
class TargetTrainResult:
    eval_loss: float
    metric: float
    metric_name: str
    n_train: int
    train_wall_sec: float
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Model loading (kept here so callers can preload once and reuse for native).
# ---------------------------------------------------------------------------


def load_backbone(model_id: str, *, device: str = "cuda", dtype: str = "bfloat16",
                  attn_implementation: str | None = None, revision: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = _resolve_device(device)
    tokenizer_cls = cast(Any, AutoTokenizer)
    model_cls = cast(Any, AutoModelForCausalLM)
    version = {"revision": revision} if revision else {}
    tok = tokenizer_cls.from_pretrained(model_id, **version)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch_dtype = getattr(torch, dtype) if resolved_device.startswith("cuda") else torch.float32
    kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = model_cls.from_pretrained(model_id, torch_dtype=torch_dtype, **version, **kwargs)
    model.to(resolved_device)
    return model, tok


def _resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"target training requested device={device!r}, but CUDA is not available. "
            "Pass --device cpu for a CPU run."
        )
    return device


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def _collate(tok: Any, batch: list[Sample], max_len: int, device: str):
    encs = [encode_response_lm(tok, s.instruction, s.response, max_len=max_len) for s in batch]
    width = max(len(e["input_ids"]) for e in encs)
    pad_id = tok.pad_token_id or 0
    ids = torch.full((len(encs), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(encs), width), dtype=torch.long)
    rmasks: list[torch.Tensor] = []
    for i, e in enumerate(encs):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        attn[i, :n] = torch.tensor(e["attention_mask"])
        rmasks.append(torch.tensor(e["response_mask"]))
    dev = _resolve_device(device)
    return ids.to(dev), attn.to(dev), rmasks


def _batch_loss(model: Any, ids, attn, rmasks, *, checkpoint_forward: bool = False) -> torch.Tensor:
    if checkpoint_forward:
        from torch.utils.checkpoint import checkpoint

        # Prefix KVs are trainable inputs, not a reusable inference cache.
        # Transformers' layer checkpointing discards past_key_values; a fresh
        # complete prompt forward preserves them on every recomputation.
        logits = checkpoint(lambda x, mask: model(input_ids=x, attention_mask=mask).logits,
                            ids, attn, use_reentrant=False)
    else:
        logits = model(input_ids=ids, attention_mask=attn).logits
    # Prompt-encoder PEFT prepends virtual-token logits.
    logits = logits[:, -ids.shape[1]:]
    losses = []
    for b, rmask in enumerate(rmasks):
        n = len(rmask)
        losses.append(response_lm_loss(logits[b, :n], ids[b, :n], rmask.to(ids.device)))
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Trainable PEFT attachment (native vs peft-library)
# ---------------------------------------------------------------------------


class _Trainable:
    """Uniform handle over native / peft-library trainable parameters."""

    def __init__(self, model: Any, params: list[torch.nn.Parameter], detach: Callable[[], None],
                 save: Callable[[Path], None] | None = None):
        self.model = model
        self.params = params
        self._detach = detach
        self.save = save
        self.extra_tokenizer: Any = None

    def detach(self) -> None:
        self._detach()


def _attach_native(model: Any, peft: PEFTConfig, seed: int) -> _Trainable:
    for p in model.parameters():
        p.requires_grad_(False)
    handle = attach_peft(model, peft, seed=seed)
    for p in handle.parameters():
        p.requires_grad_(True)
    return _Trainable(model, handle.parameters(), handle.remove,
                      lambda path: torch.save(handle.state_dict(), path / "adapter.pt"))


def prompt_config(peft: PEFTConfig):
    from peft import PrefixTuningConfig, PromptEncoderConfig

    if peft.family == "prefix":
        return PrefixTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=peft.prefix_len or 16)
    if peft.family == "ptuning":
        return PromptEncoderConfig(task_type="CAUSAL_LM", num_virtual_tokens=peft.prefix_len or 32)
    raise ValueError(f"unsupported prompt family: {peft.family}")


def _attach_peft_library(peft: PEFTConfig, cfg: TargetTrainConfig) -> _Trainable:
    """Fresh-load backbone + wrap with the peft library (prefix / ptuning)."""
    from peft import get_peft_model

    model, tok = load_backbone(cfg.backbone_model, device=cfg.device, dtype=cfg.dtype,
                               attn_implementation=cfg.attn_implementation)
    pc = prompt_config(peft)
    pmodel = get_peft_model(model, pc)
    params = [p for p in pmodel.parameters() if p.requires_grad]
    trainable = _Trainable(pmodel, params, lambda: None, pmodel.save_pretrained)
    trainable.extra_tokenizer = tok  # type: ignore[attr-defined]
    return trainable


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_loss(model: Any, tok: Any, sketch: ValidationSketch, cfg: TargetTrainConfig,
               records: list[dict] | None = None) -> float:
    if not sketch.samples:
        raise ValueError("target evaluation requires a non-empty held-out eval set")
    model.eval()
    total = 0.0
    for s in sketch.samples:
        ids, attn, rmasks = _collate(tok, [s], cfg.max_len, cfg.device)
        logits = model(input_ids=ids, attention_mask=attn).logits[0, -ids.shape[1]:]
        labels = ids[0, 1:]
        mask = rmasks[0][1:].to(device=ids.device, dtype=torch.bool)
        scope = "response"
        if not mask.any():
            mask = torch.ones_like(mask)
            scope = "full_sequence_fallback"
        log_probs = logits[:-1].float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)[mask]
        if not torch.isfinite(log_probs).all():
            raise FloatingPointError(f"non-finite evaluation token likelihoods for {s.sample_id}")
        values = log_probs.double().cpu().tolist()
        loss = -float(np.mean(values)) if values else 0.0
        total += loss
        if records is not None:
            records.append({"sample_id": s.sample_id,
                "loss_source": "model_response_log_likelihood", "loss_token_scope": scope,
                "response_token_ids": labels[mask].cpu().tolist(),
                "response_token_log_probs": values, "response_token_count": len(values),
                "response_lm_loss": loss, "response_token_probability": math.exp(-loss)})
    return total / len(sketch.samples)


def _save_prediction_records(task_metric: TaskMetric, directory: Path, losses: list[dict]) -> int:
    """Keep evaluator output and attach the likelihoods measured by the same model."""
    if not hasattr(task_metric, "save_predictions"):
        return 0
    path = directory / "predictions.jsonl"
    task_metric.save_predictions(path)
    measured = {row["sample_id"]: row for row in losses}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        if row["sample_id"] in measured:
            row.update(measured[row["sample_id"]])
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    return len(rows)


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _epoch_order(lengths: np.ndarray, rng: np.random.Generator, batch_size: int,
                 *, length_bucketing: bool) -> np.ndarray:
    """Shuffle every example once, then group nearby lengths in shuffled windows.

    Sorting only local windows retains epoch-to-epoch randomness. No incomplete
    batch is dropped: the training loop carries it into the following epoch.
    """
    order = rng.permutation(len(lengths))
    if length_bucketing:
        window = 50 * batch_size
        for start in range(0, len(order), window):
            chunk = order[start:start + window]
            ordered = chunk[np.argsort(lengths[chunk], kind="stable")]
            batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
            order[start:start + window] = np.concatenate([batches[i] for i in rng.permutation(len(batches))])
    return order


def _train_loop(model: Any, tok: Any, trainable: _Trainable, samples: list[Sample],
                peft: PEFTConfig, cfg: TargetTrainConfig, *, rank: int = 0) -> dict:
    """The same optimizer and sample stream for single-device and DDP runs."""
    from torch.nn.parallel import DistributedDataParallel

    world_size = cfg.world_size
    distributed = world_size > 1
    if cfg.attn_implementation and getattr(model.config, "_attn_implementation", None) != cfg.attn_implementation:
        raise ValueError("preloaded target backbone uses a different attention implementation")
    rng = np.random.default_rng(cfg.seed)
    global_micro_batch = cfg.batch_size * world_size
    lengths = np.array([len(encode_response_lm(tok, s.instruction, s.response,
                                             max_len=cfg.max_len)["input_ids"])
                        for s in samples])
    order = _epoch_order(lengths, rng, global_micro_batch,
                         length_bucketing=cfg.length_bucketing)
    old_use_cache = getattr(model.config, "use_cache", None)
    runner = model
    checkpoint_prompt = cfg.gradient_checkpointing and peft.family in ("prefix", "ptuning")
    try:
        if cfg.gradient_checkpointing:
            if not checkpoint_prompt:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        if distributed:
            kwargs: dict[str, Any] = ({"device_ids": [torch.device(cfg.device).index]}
                                      if cfg.device.startswith("cuda") else {})
            runner = DistributedDataParallel(model, **kwargs)
        opt = _build_optimizer(trainable.params, peft)
        scheduler = _build_scheduler(opt, peft.recipe, cfg.max_steps)
        model.train()
        # Initialization is shared, but dropout streams must differ by rank.
        torch.manual_seed(cfg.seed + rank)
        cursor = 0
        examples_seen = 0
        _synchronize(cfg.device)
        t0 = time.perf_counter()
        for step in range(cfg.max_steps):
            opt.zero_grad(set_to_none=True)
            for accumulation_step in range(cfg.gradient_accumulation_steps):
                indices: list[int] = []
                while len(indices) < global_micro_batch:
                    take = min(global_micro_batch - len(indices), len(order) - cursor)
                    indices.extend(order[cursor:cursor + take].tolist())
                    cursor += take
                    if cursor == len(order):
                        order = _epoch_order(lengths, rng, global_micro_batch,
                                             length_bucketing=cfg.length_bucketing)
                        cursor = 0
                start = rank * cfg.batch_size
                batch = [samples[j] for j in indices[start:start + cfg.batch_size]]
                ids, attn, rmasks = _collate(tok, batch, cfg.max_len, cfg.device)
                # Suppress intermediate all-reduces while accumulating gradients.
                sync = (runner.no_sync() if distributed and
                        accumulation_step + 1 < cfg.gradient_accumulation_steps else nullcontext())
                with sync:
                    loss = _batch_loss(runner, ids, attn, rmasks, checkpoint_forward=checkpoint_prompt)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite target loss at step {step}")
                    (loss / cfg.gradient_accumulation_steps).backward()
                examples_seen += global_micro_batch
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable.params, cfg.grad_clip)
            opt.step()
            scheduler.step()
            if rank == 0 and cfg.log_every > 0 and (step + 1) % cfg.log_every == 0:
                get_logger("eval.target_train").info(
                    f"step {step + 1}/{cfg.max_steps} loss={float(loss):.4f}")
        _synchronize(cfg.device)
        return {"steps": cfg.max_steps, "examples_seen": examples_seen,
                "train_wall_sec": time.perf_counter() - t0,
                "effective_batch_size": global_micro_batch * cfg.gradient_accumulation_steps}
    finally:
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_disable()
            model.config.use_cache = old_use_cache


def _distributed_train_worker(rank: int, cfg: TargetTrainConfig, peft: PEFTConfig,
                              samples: list[Sample], directory: str) -> None:
    """Spawn entry point: only tensors/data cross the process boundary, no evaluator."""
    import torch.distributed as dist

    cuda = cfg.device.startswith("cuda")
    base_index = torch.device(cfg.device).index or 0
    device = f"cuda:{base_index + rank}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(device)
    cfg = replace(cfg, device=device)
    rendezvous = Path(directory, "rendezvous").resolve().as_uri()
    dist.init_process_group("nccl" if cuda else "gloo", init_method=rendezvous,
                            rank=rank, world_size=cfg.world_size)
    trainable = None
    try:
        torch.manual_seed(cfg.seed)
        if peft.family in SUPPORTED_FAMILIES:
            model, tok = load_backbone(cfg.backbone_model, device=device, dtype=cfg.dtype,
                                       attn_implementation=cfg.attn_implementation)
            trainable = _attach_native(model, peft, cfg.seed)
        else:
            trainable = _attach_peft_library(peft, cfg)
            model, tok = trainable.model, trainable.extra_tokenizer
        stats = _train_loop(model, tok, trainable, samples, peft, cfg, rank=rank)
        if rank == 0:
            state = {name: p.detach().cpu() for name, p in model.named_parameters()
                     if p.requires_grad}
            torch.save({"state": state, "stats": stats}, Path(directory, "trained.pt"))
        dist.barrier()
    finally:
        if trainable is not None:
            trainable.detach()
        dist.destroy_process_group()


def _distributed_train(samples: list[Sample], peft: PEFTConfig, cfg: TargetTrainConfig,
                       model: Any | None) -> dict:
    import torch.multiprocessing as mp

    if cfg.device.startswith("cuda"):
        base_index = torch.device(cfg.device).index or 0
        if not torch.cuda.is_available() or base_index + cfg.world_size > torch.cuda.device_count():
            raise ValueError(f"target world_size={cfg.world_size} requires that many available CUDA "
                             f"devices starting at {cfg.device}")
    elif cfg.device != "cpu":
        raise ValueError("distributed target training supports CUDA or CPU devices")
    # A caller may cache its backbone. Release its device allocation while the
    # child processes each load a replica; restore the same object for evaluation.
    original_device = next(model.parameters()).device if model is not None else None
    if model is not None:
        model.to("cpu")
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
    try:
        with tempfile.TemporaryDirectory(prefix="pcu-target-ddp-") as directory:
            t0 = time.perf_counter()
            mp.spawn(_distributed_train_worker, args=(cfg, peft, samples, directory),
                     nprocs=cfg.world_size, join=True)
            trained = torch.load(Path(directory, "trained.pt"), map_location="cpu", weights_only=True)
            trained["allocated_wall_sec"] = time.perf_counter() - t0
            return trained
    finally:
        if model is not None:
            model.to(original_device)


def train_and_eval(
    *,
    samples: list[Sample],
    peft: PEFTConfig,
    eval_set: ValidationSketch,
    cfg: TargetTrainConfig,
    model: Any | None = None,
    tokenizer: Any | None = None,
    task_metric: TaskMetric | None = None,
) -> TargetTrainResult:
    """Fine-tune `peft` on `samples`, evaluate on `eval_set`.

    `model`/`tokenizer` may be preloaded and reused for native families (the
    adapter is detached in `finally`, restoring the backbone). prefix/ptuning
    always load a fresh backbone internally.
    """
    if not samples:
        raise ValueError("target training requires at least one selected sample")
    if not eval_set.samples:
        raise ValueError("target evaluation requires a non-empty held-out eval set")
    if task_metric is None:
        raise ValueError(
            "target training requires task_metric; eval_loss is logged as an auxiliary "
            "diagnostic and is not used as the primary downstream metric"
        )

    if min(cfg.max_steps, cfg.batch_size, cfg.gradient_accumulation_steps, cfg.world_size) <= 0:
        raise ValueError("target max_steps, batch_size, gradient_accumulation_steps and world_size "
                         "must be positive")
    _resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    _synchronize(cfg.device)
    total_start = time.perf_counter()
    distributed_result = (_distributed_train(samples, peft, cfg, model)
                          if cfg.world_size > 1 else None)

    use_native = peft.family in SUPPORTED_FAMILIES
    if use_native:
        if model is None or tokenizer is None:
            model, tokenizer = load_backbone(cfg.backbone_model, device=cfg.device, dtype=cfg.dtype,
                                             attn_implementation=cfg.attn_implementation)
        trainable = _attach_native(model, peft, cfg.seed)
        tok = tokenizer
    else:
        trainable = _attach_peft_library(peft, cfg)
        model = trainable.model
        tok = trainable.extra_tokenizer  # type: ignore[attr-defined]

    if cfg.output_dir is not None:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if distributed_result is None:
            stats = _train_loop(model, tok, trainable, samples, peft, cfg)
        else:
            state = distributed_result["state"]
            params = {name: p for name, p in model.named_parameters() if p.requires_grad}
            if params.keys() != state.keys():
                raise ValueError("distributed target checkpoint does not match the attached PEFT")
            with torch.no_grad():
                for name, p in params.items():
                    p.copy_(state[name].to(p.device, p.dtype))
            stats = distributed_result["stats"]

        training_record = {"peft": asdict(peft), "config": asdict(cfg),
                           "selected_ids": [s.sample_id for s in samples], **stats,
                           "status": "trained"}
        if cfg.output_dir is not None:
            if trainable.save is not None:
                trainable.save(cfg.output_dir)
            (cfg.output_dir / "training.json").write_text(json.dumps(
                training_record, indent=2, default=str, allow_nan=False))

        _synchronize(cfg.device)
        evaluation_start = time.perf_counter()
        loss_records: list[dict] = []
        previous_predictions = getattr(task_metric, "predictions", None)
        if isinstance(previous_predictions, list):
            previous_predictions.clear()
        try:
            eval_loss = _eval_loss(model, tok, eval_set, cfg, records=loss_records)
            if cfg.output_dir is not None:
                (cfg.output_dir / "response_likelihoods.jsonl").write_text("".join(
                    json.dumps(row, allow_nan=False) + "\n" for row in loss_records))
            metric_value = task_metric(model, tok)
            if isinstance(metric_value, tuple):
                metric_name, raw_metric = metric_value
                metric = float(raw_metric)
            else:
                metric_name = str(getattr(task_metric, "metric_name", "task_metric"))
                metric = float(metric_value)
            if not math.isfinite(eval_loss) or not math.isfinite(metric):
                raise FloatingPointError("non-finite held-out task metric or loss")
        except BaseException as exc:
            if cfg.output_dir is not None:
                (cfg.output_dir / "response_likelihoods.jsonl").write_text("".join(
                    json.dumps(row, allow_nan=False) + "\n" for row in loss_records))
                count = _save_prediction_records(task_metric, cfg.output_dir, loss_records)
                (cfg.output_dir / "evaluation.json").write_text(json.dumps({
                    "status": "failed", "task": getattr(task_metric, "task_name", None),
                    "examples": len(eval_set.samples), "predictions_saved": count,
                    "exception_type": type(exc).__name__, "error": str(exc),
                }, indent=2))
            raise
        _synchronize(cfg.device)
        evaluation_wall = time.perf_counter() - evaluation_start
        if cfg.output_dir is not None:
            count = _save_prediction_records(task_metric, cfg.output_dir, loss_records)
            training_record.update(status="complete", eval_loss=eval_loss,
                                   metric=metric, metric_name=metric_name)
            (cfg.output_dir / "training.json").write_text(json.dumps(
                training_record, indent=2, default=str, allow_nan=False))
            (cfg.output_dir / "evaluation.json").write_text(json.dumps({
                "status": "complete", "task": getattr(task_metric, "task_name", None),
                "examples": len(eval_set.samples), "predictions_saved": count,
                "metric_name": metric_name, "metric": metric, "eval_loss": eval_loss,
                "loss_source": "model_response_log_likelihood",
                "loss_aggregation": "mean_per_example_response_token_cross_entropy",
                "predictions_file": "predictions.jsonl" if count else None,
                "likelihoods_file": "response_likelihoods.jsonl",
                "code_runtime": getattr(task_metric, "code_runtime", None),
                "protocol": {name: getattr(task_metric, name) for name in (
                    "max_new_tokens", "max_len", "code_samples", "code_temperature", "code_image")
                    if hasattr(task_metric, name)},
            }, indent=2, allow_nan=False))
    finally:
        trainable.detach()

    _synchronize(cfg.device)
    total_wall = time.perf_counter() - total_start
    distributed_wall = (distributed_result["allocated_wall_sec"]
                        if distributed_result is not None else 0.0)
    # During DDP all replicas are allocated; the parent evaluation uses only one
    # device. Account for startup/checkpoint time as well as optimizer steps.
    gpu_hours = ((total_wall + (cfg.world_size - 1) * distributed_wall) / 3600.0
                 if cfg.device.startswith("cuda") else 0.0)
    evaluation_gpu_hours = evaluation_wall / 3600.0 if cfg.device.startswith("cuda") else 0.0
    return TargetTrainResult(
        eval_loss=eval_loss,
        metric=metric,
        metric_name=metric_name,
        n_train=len(samples),
        train_wall_sec=stats["train_wall_sec"],
        extra={"family": peft.family, "backend": "native" if use_native else "peft_lib",
               "train_world_size": cfg.world_size, "effective_batch_size": stats["effective_batch_size"],
               "examples_seen": stats["examples_seen"], "attn_implementation": cfg.attn_implementation,
               "length_bucketing": cfg.length_bucketing,
               "target_train_eval_gpu_hours": gpu_hours, "evaluation_wall_sec": evaluation_wall,
               "training_gpu_hours": gpu_hours - evaluation_gpu_hours,
               "evaluation_gpu_hours": evaluation_gpu_hours,
               "distributed_allocated_wall_sec": distributed_wall,
               "evaluation_file": str(cfg.output_dir / "evaluation.json") if cfg.output_dir else None,
               "predictions_file": str(cfg.output_dir / "predictions.jsonl")
                   if cfg.output_dir and hasattr(task_metric, "save_predictions") else None,
               "likelihoods_file": str(cfg.output_dir / "response_likelihoods.jsonl")
                   if cfg.output_dir else None},
    )


def _build_optimizer(params: list[torch.nn.Parameter], peft: PEFTConfig) -> torch.optim.Optimizer:
    from pcu_select.hi_fidelity.short_update import _build_optimizer as build
    return build(params, peft.recipe)


def _build_scheduler(opt: torch.optim.Optimizer, recipe: PEFTRecipe, num_training_steps: int) -> Any:
    """LR schedule with warmup, per the PEFT recipe (design §8.3 encodes both into r_p).

    `recipe.scheduler` ∈ {cosine, linear, constant, constant_with_warmup} maps
    directly onto `transformers.get_scheduler`; `warmup_ratio` → warmup steps.
    Keeping this on the recipe (not a fixed global) means every method trains the
    target PEFT under the *same* schedule, preserving the compute-matched protocol.
    """
    from transformers import get_scheduler

    num_warmup = max(0, int(recipe.warmup_ratio * num_training_steps))
    return get_scheduler(
        recipe.scheduler,
        optimizer=opt,
        num_warmup_steps=num_warmup,
        num_training_steps=max(1, num_training_steps),
    )
