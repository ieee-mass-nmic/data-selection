"""Shared plumbing for the E1–E5 runner scripts.

The five experiments are just different *loops* over the same primitive:
"select a subset with method M for (PEFT p, task t, budget b, seed s), train the
target PEFT on it, evaluate, and record one ResultRow". That primitive is
`run_cell`. Everything experiment-specific (which cells to run, mismatch
matrices, calibration) stays in the per-experiment scripts.

Assumes an offline run already populated `--workdir` (feature cache, per-task
`z_t`/`task_grad` artifacts, and a trained scorer) — see scripts/build_features,
encode_task, compute_lo_fidelity, train_scorer. Use `--selection-only` to
exercise the matrix/plumbing without loading a 7B backbone (records selection +
ranking metrics + set stats, skips target training).
"""

from __future__ import annotations

import argparse
import json
from importlib import import_module
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from pcu_select.baselines import BaselineInputs, score_baseline, select_baseline
from pcu_select.data import JsonlPool, load_sketch
from pcu_select.eval import metrics
from pcu_select.eval.target_train import TargetTrainConfig, load_backbone, train_and_eval
from pcu_select.hi_fidelity.native_peft import SUPPORTED_FAMILIES
from pcu_select.experiments import TASKS, ResultRow, resolve_model, resolve_peft, write_result
from pcu_select.features.cache import FeatureCache
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.apply import run_apply
from pcu_select.scorer.inference import ScorerInference, InferenceConfig
from pcu_select.cost.accounting import CostAccountant
from pcu_select.selection.budget import resolve_budget
from pcu_select.utils.seeding import stable_hash
from pcu_select.types import (
    ApplyConfig,
    PEFTConfig,
    Sample,
    TaskConfig,
    ValidationSketch,
    WorkDirLayout,
)
from pcu_select.utils import get_logger

log = get_logger("experiments")
MetricFactory = Callable[..., Callable[[Any, Any], float | tuple[str, float]]]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workdir", type=Path, required=True,
                        help="Offline run dir (feature cache + z_t/task_grad + scorer).")
    parser.add_argument("--pool", type=Path, required=True, help="Candidate pool jsonl.")
    parser.add_argument("--scorer", type=Path, default=None,
                        help="Scorer ckpt for the `pcu` method (default: <workdir>/scorer/ckpt_b.pt).")
    parser.add_argument("--eval-dir", type=Path, required=True,
                        help="Dir with held-out eval sets <task>.jsonl for target eval.")
    parser.add_argument("--task-metric-factory", type=str, default="pcu_select.eval.task_metrics:build_task_metric",
                        help=("Python callable module:function. It is called once per task as "
                              "factory(task_name=..., task_id=..., metric_name=..., "
                              "eval_set=..., args=...) and must return "
                              "task_metric(model, tokenizer). Required unless --selection-only."))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--code-samples", type=int, default=20)
    parser.add_argument("--code-temperature", type=float, default=0.2)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--code-image", default="python:3.11-slim")
    parser.add_argument("--model", type=str, default="llama2-7b",
                        help="Registry backbone tag, local checkpoint directory, or Hugging Face model ID.")
    parser.add_argument("--tasks", type=str, nargs="+", default=["gsm8k", "humaneval", "mmlu", "tydiqa"])
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--selection-seed", type=int, default=0,
                        help="Fix selector randomness across target-training seeds.")
    parser.add_argument("--sketch-seed", type=int, default=0,
                        help="Which persisted sketch to use as the selection query.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1,
                        help="Global batch = per-device batch × accumulation steps × target world size.")
    parser.add_argument("--target-world-size", type=int, default=1,
                        help="Number of GPUs used by each target training run (paper: 8).")
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa", "flash_attention_2"], default=None)
    parser.add_argument("--length-bucketing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--paper-protocol", action="store_true",
                        help="Reject target-training, pool, feature and sketch settings that differ from the paper.")
    parser.add_argument("--semantic-review-policy", choices=["screened", "adjudicated"],
                        default="adjudicated", help="Paper runs require every semantic neighbor pair resolved.")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--eval-cap", type=int, default=None, help="Optional limit on held-out evaluation samples.")
    parser.add_argument("--selection-only", action="store_true",
                        help="Skip target training; record selection + ranking metrics only.")
    parser.add_argument("--allow-missing-hi-labels", action=argparse.BooleanOptionalAction,
                        default=True,
                        help=("Allow runs without ranking labels (default outside --paper-protocol); "
                              "unavailable ranking metrics are written as JSON null."))
    cutoff = parser.add_mutually_exclusive_group()
    cutoff.add_argument("--ranking-k", type=int, default=None,
                        help="Absolute ranking cutoff; each evaluated condition must have n > k.")
    cutoff.add_argument("--ranking-top-fraction", type=float, default=.1,
                        help="Top fraction per ranking condition (default 0.1); records actual n and k.")
    parser.add_argument("--results", type=Path, default=None,
                        help="Results JSONL (default: <workdir>/results/<EXP>.jsonl).")


def _load_callable(spec: str) -> Callable[..., Any]:
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"expected callable spec 'module:function', got {spec!r}")
    module = import_module(module_name)
    obj: Any = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec!r} resolved to a non-callable object")
    return obj


def _paper_model_errors(model: str, protocol: dict) -> list[str]:
    """Accept downloaded models with the paper's basic architectures."""
    errors = []
    backbone = Path(model).expanduser()
    if backbone.is_dir():
        try:
            cfg = json.loads((backbone / "config.json").read_text())
            if cfg.get("model_type") != "llama" or cfg.get("hidden_size") != 4096:
                errors.append("local target must use the Llama-2-7B architecture (llama, hidden_size=4096)")
        except (OSError, ValueError) as exc:
            errors.append(f"cannot read local target config: {exc}")
        if Path(protocol.get("selector_model", "")).expanduser().resolve() != backbone.resolve():
            errors.append("local target and feature selector must use the same model directory")
    else:
        if resolve_model(model).hf_id != "meta-llama/Llama-2-7b-hf":
            errors.append("model must be the Llama-2-7B backbone")
        if protocol.get("selector_model") != "meta-llama/Llama-2-7b-hf":
            errors.append("feature selector_model must be meta-llama/Llama-2-7b-hf")
    semantic = protocol.get("semantic_model", "")
    if semantic and Path(semantic).expanduser().is_dir():
        try:
            cfg = json.loads((Path(semantic).expanduser() / "config.json").read_text())
            if cfg.get("model_type") != "mpnet" or cfg.get("hidden_size") != 768:
                errors.append("local semantic model must use MPNet with hidden_size=768")
        except (OSError, ValueError) as exc:
            errors.append(f"cannot read local semantic config: {exc}")
    elif semantic != "sentence-transformers/all-mpnet-base-v2":
        errors.append("semantic_model must be all-mpnet-base-v2 or its local directory")
    return errors


def validate_paper_run(args, pool, cache, protocol) -> None:
    """Fail before an expensive run when declared paper inputs have drifted."""
    expected = {"max_steps": 1000, "max_len": 1024, "target_batch_size": 16,
                "gradient_accumulation_steps": 1, "target_world_size": 8,
                "dtype": "bfloat16", "gradient_checkpointing": True,
                "attn_implementation": "flash_attention_2", "length_bucketing": True,
                "selection_seed": 0, "sketch_seed": 0, "eval_cap": None,
                "code_samples": 20, "code_temperature": 0.2, "seeds": [0, 1, 2],
                "semantic_review_policy": "adjudicated"}
    errors = [f"{key}={getattr(args, key, None)!r}, expected {value!r}"
              for key, value in expected.items() if getattr(args, key, None) != value]
    errors.extend(_paper_model_errors(args.model, protocol))
    if not getattr(args, "device", "").startswith("cuda"):
        errors.append("paper target training requires CUDA devices")
    if len(pool) != 300_000:
        errors.append(f"candidate pool has {len(pool)} rows, expected 300000")
    feature_expected = {"n_layers_total": 32, "n_layers_signature": 8, "d_proj": 256,
                        "global_seed": 0, "max_len": 1024, "gradient_storage_dtype": "bfloat16",
                        "model_dtype": "bfloat16"}
    errors.extend(f"feature {key} must be {value!r}" for key, value in feature_expected.items()
                  if protocol.get(key) != value)
    if cache.feature_dimensions() != {"semantic": 768, "difficulty": 16, "activation": 64}:
        errors.append("sample features must have dimensions 768 + 16 + 64")
    try:
        pool_ids = [sample.sample_id for sample in pool]
        if cache.read_sample_id_index() != pool_ids:
            errors.append("gradient-cache sample IDs/order differ from the candidate pool")
        cached_ids = pd.read_parquet(cache.paths.parquet, columns=["sample_id"])["sample_id"].tolist()
        if cached_ids != pool_ids:
            errors.append("feature-cache sample IDs/order differ from the candidate pool")
    except (OSError, KeyError, ValueError, AttributeError) as exc:
        errors.append(f"missing or invalid feature sample-ID index: {exc}")
    from pcu_select.data.audit import validate_paper_data_artifacts

    try:
        provenance = validate_paper_data_artifacts(args.pool, args.eval_dir,
            review_policy=getattr(args, "semantic_review_policy", "adjudicated"))
        from dataclasses import asdict
        from pcu_select.utils.seeding import stable_hash

        for task in args.tasks:
            sketch = load_sketch(Path(args.workdir) / "task/sketches" / f"{task}_0.json")
            declared = provenance["sketches"][task]
            content_id = stable_hash({"name": task, "samples": [asdict(s) for s in sketch.samples]})
            if (sketch.sketch_seed != 0 or sketch.task_id != declared["task_id"]
                    or content_id != declared["task_id"]
                    or [sample.sample_id for sample in sketch.samples] != declared["sample_ids"]):
                errors.append(f"{task}: task sketch differs from prepared paper data provenance")
    except (ValueError, OSError, KeyError) as exc:
        errors.append(str(exc))
    if errors:
        raise ValueError("paper protocol mismatch: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# Context shared across all cells of a run
# ---------------------------------------------------------------------------


@dataclass
class TaskCtx:
    name: str
    task_id: str
    metric_name: str
    sketch: ValidationSketch  # selection query
    eval_set: ValidationSketch  # held-out target eval
    inp: BaselineInputs
    z_t: np.ndarray
    hi_labels: pd.DataFrame | None  # high-fidelity truth for ranking metrics


class RunContext:
    def __init__(self, args: argparse.Namespace, experiment: str):
        self.args = args
        self.experiment = experiment
        self.layout = WorkDirLayout(args.workdir)
        self.cache = FeatureCache(self.layout.features)
        self._metric_factory = (
            _load_callable(args.task_metric_factory) if args.task_metric_factory else None
        )
        if not args.selection_only and self._metric_factory is None:
            raise ValueError(
                "full target evaluation requires --task-metric-factory. "
                "Use --selection-only for selection/ranking smoke tests without target training."
            )
        n_layers = resolve_model(args.model).n_layers
        protocol_path = self.layout.features / "protocol.json"
        protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
        if protocol.get("n_layers_total", n_layers) != n_layers:
            raise ValueError("feature cache and experiment backbone depth differ; build matching features")
        self.n_layers = n_layers
        self.n_layers_sig = protocol.get("n_layers_signature", min(8, n_layers))
        self.sites = SiteSpace.uniform(n_layers_total=n_layers, k=self.n_layers_sig)
        self.accountant = CostAccountant(self.layout.cost / "accounting.jsonl", device=args.device)
        self.last_selection_gpu_h = 0.0
        self.pool = JsonlPool.from_jsonl(args.pool)
        if getattr(args, "paper_protocol", False):
            validate_paper_run(args, self.pool, self.cache, protocol)
        self.scorer_ckpt = args.scorer or (self.layout.scorer / "ckpt_b.pt")
        self.results_path = args.results or (args.workdir / "results" / f"{experiment}.jsonl")
        self._backbone: tuple[Any, Any] | None = None
        self._scorer: ScorerInference | None = None
        self._hi: pd.DataFrame | None = self._load_hi_labels()
        self._tasks: dict[str, TaskCtx] = {}
        self._task_metrics: dict[str, Callable[[Any, Any], float | tuple[str, float]]] = {}
        self._baseline_template: BaselineInputs | None = None
        self._selections: dict[tuple, tuple[list[str], float, np.ndarray | None]] = {}
        # Keep the originating selector with its returned subset, including reused
        # source subsets evaluated on a different PEFT in E4.
        self._selection_sources: dict[int, tuple[list[str], dict]] = {}

    # ---- lazy heavy resources ----
    def backbone(self) -> tuple[Any, Any]:
        if self._backbone is None:
            spec = resolve_model(self.args.model)
            log.info(f"loading backbone {spec.hf_id}")
            with self.accountant.stage("target_load"):
                self._backbone = load_backbone(spec.hf_id, device=self.args.device, dtype=self.args.dtype,
                    attn_implementation=getattr(self.args, "attn_implementation", None))
        return self._backbone

    def scorer(self) -> ScorerInference:
        if self._scorer is None:
            self._scorer = ScorerInference(self.scorer_ckpt, cfg=InferenceConfig(device=self.args.device))
        return self._scorer

    def _load_hi_labels(self) -> pd.DataFrame | None:
        p = self.layout.labels / "hi_eval.parquet"
        if p.exists():
            return pd.read_parquet(p)
        if self.args.allow_missing_hi_labels and not getattr(self.args, "paper_protocol", False):
            return None
        raise FileNotFoundError(
            f"missing high-fidelity labels at {p}. Run build_hi_fidelity.py first, or pass "
            "--allow-missing-hi-labels outside --paper-protocol to omit ranking diagnostics."
        )

    def task_metric(self, tc: TaskCtx) -> Callable[[Any, Any], float | tuple[str, float]] | None:
        if self._metric_factory is None:
            return None
        if tc.task_id not in self._task_metrics:
            metric = self._metric_factory(
                task_name=tc.name,
                task_id=tc.task_id,
                metric_name=tc.metric_name,
                eval_set=tc.eval_set,
                args=self.args,
            )
            if not callable(metric):
                raise TypeError("--task-metric-factory must return a callable task metric")
            if not hasattr(metric, "metric_name"):
                try:
                    setattr(metric, "metric_name", tc.metric_name)
                except Exception:
                    pass
            self._task_metrics[tc.task_id] = metric
        return self._task_metrics[tc.task_id]

    # ---- per-task artifacts ----
    def task(self, name: str) -> TaskCtx:
        if name in self._tasks:
            return self._tasks[name]
        if name not in TASKS:
            raise KeyError(f"unknown task {name!r}; known registry tasks: {sorted(TASKS)}")
        metric_name = TASKS[name].metric
        sketch_path = self.layout.task / "sketches" / f"{name}_{self.args.sketch_seed}.json"
        sketch = load_sketch(sketch_path)
        if getattr(self.args, "paper_protocol", False) and len(sketch.samples) != 32:
            raise ValueError(f"paper protocol requires 32 sketch samples for {name}")
        tid = sketch.task_id
        z_t = np.load(self.layout.task / f"z_t_{tid}.npy").astype(np.float32)
        tg_path = self.layout.task / f"task_grad_{tid}.npy"
        task_grad = self.cache.read_task_grad_signature(tg_path) if tg_path.exists() else None
        # Selection-query joint embedding ≈ semantic slice of the pooled task vector.
        if self._baseline_template is None:
            self._baseline_template = BaselineInputs.from_cache(
                self.cache, self.sites, sample_ids=[s.sample_id for s in self.pool])
        joint_dim = self._baseline_template.joint.shape[1]
        inp = replace(self._baseline_template, task_query_joint=z_t[:joint_dim],
                      task_grad=task_grad, task_id=tid)
        eval_set = self._load_eval_set(name, tid)
        training_prompts = {s.instruction for s in self.pool} | {s.instruction for s in sketch.samples}
        if any(s.instruction in training_prompts for s in eval_set.samples):
            raise ValueError(f"{name}: held-out evaluation overlaps training/sketch prompts")
        hi = None
        if self._hi is not None:
            hi = self._hi[self._hi["task_id"] == tid]
        ctx = TaskCtx(name=name, task_id=tid, metric_name=metric_name,
                      sketch=sketch, eval_set=eval_set,
                      inp=inp, z_t=z_t, hi_labels=hi)
        self._tasks[name] = ctx
        return ctx

    def _load_eval_set(self, name: str, task_id: str) -> ValidationSketch:
        path = self.args.eval_dir / f"{name}.jsonl"
        pool = JsonlPool.from_jsonl(path, identity="record")
        samples: list[Sample] = list(pool)[: self.args.eval_cap]
        if not samples:
            raise ValueError(f"held-out eval set is empty after --eval-cap for task {name!r}: {path}")
        return ValidationSketch(task_id=task_id, samples=samples, sketch_seed=0)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _pcu_dense(ctx: RunContext, peft: PEFTConfig, tc: TaskCtx,
               scorer: ScorerInference | None = None
               ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Score every cached sample with the scorer for the target (peft, task)."""
    feats = ctx.cache.read_features()
    ids = tc.inp.sample_ids
    z_x = np.stack([feats[i].as_z_x() for i in ids], axis=0)
    z_p = encode_peft(peft, ctx.sites)[None, :]
    mu, sigma = (scorer or ctx.scorer()).score(z_x, z_p, tc.z_t[None, :])
    return ids, mu, sigma


def pcu_variant_select(
    ctx: RunContext, peft: PEFTConfig, tc: TaskCtx, budget: float, *,
    scorer: ScorerInference | None = None, strategy: str = "adaptive",
    alpha: float = 0.6, lambda_unc: float = 0.2,
    scorer_checkpoint: Path | str | None = None,
) -> tuple[list[str], np.ndarray]:
    """Apply-time PCU variant for E3/E7 selection-strategy ablations.

    strategy ∈ {"global_topk", "uniform_cluster", "adaptive"}. Returns
    (selected_ids, final_policy_ranking). Representation/condition ablations (-z_p, -z_t,
    lo-only, …) instead pass an alternate `scorer` trained offline.
    """
    from pcu_select.selection.adaptive_quota import QuotaConfig
    from pcu_select.selection.selector import (
        SelectorConfig, select as cluster_select, selection_ranking,
    )

    previous = len(ctx.accountant.read_events())
    with ctx.accountant.stage("apply_score", peft_id=peft.peft_id, task_id=tc.task_id):
        ids, mu, sigma = _pcu_dense(ctx, peft, tc, scorer)
    n = len(ids)
    k = resolve_budget(budget, n)
    q = mu - lambda_unc * sigma
    with ctx.accountant.stage("apply_select", peft_id=peft.peft_id, task_id=tc.task_id):
        if strategy == "global_topk":
            top = np.argsort(-q, kind="stable")[:k]
            selected = [ids[i] for i in top]
        else:
            joint = ctx.task(tc.name).inp.joint
            a = 0.0 if strategy == "uniform_cluster" else alpha
            res = cluster_select(
                sample_ids=ids, mu=mu, sigma=sigma, joint_embeddings=joint, budget=k,
                cfg=SelectorConfig(lambda_unc=lambda_unc, quota=QuotaConfig(alpha=a)),
            )
            selected = res.selected_ids
    ctx.last_selection_gpu_h = sum(e.gpu_hours for e in ctx.accountant.read_events()[previous:])
    checkpoint = scorer_checkpoint if scorer is not None else ctx.scorer_ckpt
    ctx._selection_sources[id(selected)] = (selected, {
        "method": "pcu", "peft_id": peft.peft_id, "task_id": tc.task_id,
        "scorer_checkpoint": str(checkpoint) if checkpoint is not None else None,
        "dense_score_role": "final_policy_ranking", "strategy": strategy,
        "alpha": alpha, "lambda_unc": lambda_unc,
        "selection_score_rule": "mu - lambda_unc * sigma",
        "ranking_rule": "selected first; q descending within selected and rejected; candidate-order ties",
        "ranking_scores": {"mu": mu, "sigma": sigma, "q": q},
    })
    return selected, selection_ranking(ids, selected, q)


def select(ctx: RunContext, method: str, peft_name: str, tc: TaskCtx, budget: float, seed: int,
           *, support_policy: str = "deployment",
           ) -> tuple[list[str], float, np.ndarray | None]:
    """Return (selected_ids, select_wall_sec, dense_scores_or_None)."""
    if support_policy != "deployment" and method != "pcu":
        raise ValueError("support_policy only applies to PCU selection")
    peft = resolve_peft(peft_name, ctx.args.model)
    t0 = time.time()
    ctx.last_selection_gpu_h = 0.0
    if method == "pcu":
        previous_events = len(ctx.accountant.read_events())
        details: dict = {}
        task_cfg = TaskConfig(name=tc.name, task_id=tc.task_id, sketch=tc.sketch)
        ids = run_apply(
            candidate_pool=ctx.pool, peft_target=peft, task_target=task_cfg,
            budget=budget, scorer_ckpt=ctx.scorer_ckpt, cfg=ApplyConfig(device=ctx.args.device,
            n_layers_total=ctx.n_layers, n_layers_signature=ctx.n_layers_sig), scores_out=details,
            workdir=ctx.args.workdir,
            support_policy=support_policy,
        )
        expected_route = "pcu_zero_shot" if support_policy == "zero_shot" else "pcu"
        if details["route"] != expected_route:
            raise ValueError(
                f"experiment method='pcu' resolved to {details['route']!r}; "
                "run the per-target baseline or calibration experiment explicitly "
                "so method labels and prerequisite costs remain correct"
            )
        ctx.last_selection_gpu_h = sum(e.gpu_hours for e in ctx.accountant.read_events()[previous_events:])
        ctx._selection_sources[id(ids)] = (ids, {
            "method": method, "peft_id": peft.peft_id, "task_id": tc.task_id,
            "scorer_checkpoint": str(ctx.scorer_ckpt), "dense_score_role": "scorer_mean",
            "selection_dir": str(details["output_dir"]), "route": details["route"],
        })
        return ids, time.time() - t0, details["mu"]
    with CostAccountant(ctx.accountant.path, device="cpu").stage("baseline_select", peft_id=peft.peft_id, task_id=tc.task_id):
        ids = select_baseline(method, tc.inp, budget=budget, peft=peft, seed=ctx.args.selection_seed)
        scores = score_baseline(method, tc.inp, peft)
    ctx._selection_sources[id(ids)] = (ids, {
        "method": method, "peft_id": peft.peft_id, "task_id": tc.task_id,
        "scorer_checkpoint": None,
        "dense_score_role": "baseline_score" if scores is not None else "none",
    })
    return ids, time.time() - t0, scores


# ---------------------------------------------------------------------------
# Ranking metrics vs high-fidelity truth
# ---------------------------------------------------------------------------


def ranking_metrics(ctx: RunContext, tc: TaskCtx, peft: PEFTConfig,
                    dense_scores: np.ndarray | None, *,
                    metadata: dict | None = None) -> dict[str, float]:
    out = {"spearman": float("nan"), "kendall_tau": float("nan"), "ndcg_at_k": float("nan"),
           "topk_hit_rate": float("nan"), "pairwise_acc": float("nan")}
    requested_k = getattr(ctx.args, "ranking_k", None)
    top_fraction = getattr(ctx.args, "ranking_top_fraction", .1)
    info = metadata if metadata is not None else {}
    info.update(n=0, k=None, k_fraction=None, requested_k=requested_k,
                top_fraction=top_fraction if requested_k is None else None,
                k_policy="absolute" if requested_k is not None else "ceil_fraction_capped_below_n",
                status="unavailable")
    if dense_scores is None or tc.hi_labels is None or tc.hi_labels.empty:
        return out
    hi = tc.hi_labels[tc.hi_labels["peft_id"] == peft.peft_id]
    if hi.empty:
        return out
    id_to_idx = {sid: i for i, sid in enumerate(tc.inp.sample_ids)}
    rows = [(id_to_idx[s], u) for s, u in zip(hi["sample_id"], hi["u_hi"]) if s in id_to_idx]
    info["n"] = len(rows)
    if len(rows) < 2:
        info["status"] = "insufficient_labels"
        return out
    k = metrics.ranking_k(len(rows), k=requested_k, top_fraction=top_fraction)
    info.update(k=k, k_fraction=k / len(rows), status="evaluated")
    idx = np.array([r[0] for r in rows])
    truth = np.array([r[1] for r in rows], dtype=np.float64)
    pred = dense_scores[idx]
    out["spearman"] = metrics.spearman(pred, truth)
    out["kendall_tau"] = metrics.kendall_tau(pred, truth)
    out["ndcg_at_k"] = metrics.ndcg_at_k(pred, truth, k)
    out["topk_hit_rate"] = metrics.topk_hit_rate(pred, truth, k)
    out["pairwise_acc"] = metrics.pairwise_acc(pred, truth)
    return out


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def _save_selection(ctx: RunContext, tc: TaskCtx, peft: PEFTConfig, *,
                    peft_name: str, budget: float, ids: list[str], method_tag: str,
                    dense: np.ndarray | None, extra: dict) -> dict:
    """Persist the actual subset and ranking input once per selection condition."""
    registered = ctx._selection_sources.get(id(ids))
    source = dict(registered[1]) if registered is not None else {}
    ranking_scores = source.pop("ranking_scores", {})
    for name in ("scorer_checkpoint", "calibration_checkpoint", "dense_score_role"):
        if name in extra:
            source[name] = str(extra[name]) if isinstance(extra[name], Path) else extra[name]
    source_peft = extra.get("source_peft", extra.get("src_peft", peft_name))
    source.setdefault("peft_id", resolve_peft(source_peft, ctx.args.model).peft_id)
    source.setdefault("task_id", tc.task_id)
    source.setdefault("method", method_tag)
    source.setdefault("scorer_checkpoint", None)
    if "dense_score_role" not in source:
        source["dense_score_role"] = ("calibrated_scorer_mean" if method_tag.startswith("pcu_cal")
            else "scorer_mean" if method_tag.startswith("pcu") else "ranking_score")
    candidate_ids = tc.inp.sample_ids
    arrays = {"sample_ids": np.asarray(candidate_ids, dtype=str)}
    arrays.update(ranking_scores)
    if dense is not None:
        values = np.asarray(dense)
        if values.shape != (len(candidate_ids),):
            raise ValueError("dense scores must have one value per candidate in candidate order")
        arrays["dense"] = values
    request = {
        "experiment": ctx.experiment, "method": method_tag, "model": ctx.args.model,
        "peft": peft_name, "peft_id": peft.peft_id, "task": tc.name, "task_id": tc.task_id,
        "budget": budget, "selection_seed": ctx.args.selection_seed,
        "sketch_seed": ctx.args.sketch_seed, "n_candidates": len(candidate_ids),
        "n_selected": len(ids), "pool": str(ctx.args.pool),
        "feature_dir": str(ctx.cache.paths.root),
        "sketch_file": str(ctx.layout.task / "sketches" / f"{tc.name}_{ctx.args.sketch_seed}.json"),
        "task_vector_file": str(ctx.layout.task / f"z_t_{tc.task_id}.npy"),
        "ranking_labels_file": str(ctx.layout.labels / "hi_eval.parquet"),
        "source": source, "dense_available": dense is not None,
        "dense_usage": "ranking_metrics" if dense is not None else None,
    }
    condition = stable_hash({"request": request, "candidate_ids": candidate_ids, "selected_ids": ids,
                             "dense": arrays["dense"].tolist() if dense is not None else None})
    directory = ctx.layout.selection / "experiments" / condition
    directory.mkdir(parents=True, exist_ok=True)
    selected_file, scores_file = directory / "selected.txt", directory / "scores.npz"
    selected_file.write_text("\n".join(ids) + "\n")
    np.savez_compressed(scores_file, **arrays)
    (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    return {"selection_dir": str(directory), "selected_file": str(selected_file),
            "scores_file": str(scores_file), "selection_request_file": str(directory / "request.json")}


def evaluate_selection(
    ctx: RunContext, *, peft_name: str, task_name: str, budget: float, seed: int,
    ids: list[str], method_tag: str, dense: np.ndarray | None = None,
    select_sec: float = 0.0, extra: dict | None = None, train: bool | None = None,
    select_gpu_h: float = 0.0,
) -> ResultRow:
    """Given already-selected `ids`, compute ranking metrics, optionally
    train+eval the target PEFT, write and return the ResultRow. Shared by every
    experiment so the train/eval/record path stays identical across E1–E5."""
    tc = ctx.task(task_name)
    peft = resolve_peft(peft_name, ctx.args.model)
    artifacts = _save_selection(ctx, tc, peft, peft_name=peft_name, budget=budget,
                               ids=ids, method_tag=method_tag, dense=dense, extra=extra or {})
    ranking_info: dict = {}
    rank = ranking_metrics(ctx, tc, peft, dense, metadata=ranking_info)
    registered = ctx._selection_sources.get(id(ids))
    source = registered[1] if registered is not None else {}
    ranking_info["score_role"] = source.get("dense_score_role", "ranking_score")
    diagnostics = {}
    for name, values in source.get("ranking_scores", {}).items():
        if name in {"mu", "q"}:
            diagnostics[name] = ranking_metrics(ctx, tc, peft, values)
    row = ResultRow(
        experiment=ctx.experiment, method=method_tag, peft=peft_name,
        task=task_name, budget=budget, seed=seed, model=ctx.args.model,
        select_gpu_h=select_gpu_h, extra={"n_selected": len(ids), "select_wall_sec": select_sec,
                                        **(extra or {}), **artifacts, "ranking": ranking_info,
                                        "ranking_diagnostics": diagnostics},
        **rank,
    )
    do_train = (not ctx.args.selection_only) if train is None else train
    if do_train:
        samples = ctx.pool.take(ids)
        task_metric = ctx.task_metric(tc)
        if task_metric is None:
            raise ValueError("target training requested but no task metric factory is configured")
        model, tok = (ctx.backbone() if peft.family in SUPPORTED_FAMILIES else (None, None))
        run_id = stable_hash([ctx.experiment, peft_name, task_name, budget, seed, method_tag, ids])
        cfg = TargetTrainConfig(
            output_dir=ctx.layout.root / "targets" / run_id, max_len=ctx.args.max_len,
            backbone_model=resolve_model(ctx.args.model).hf_id, device=ctx.args.device,
            max_steps=ctx.args.max_steps, batch_size=ctx.args.target_batch_size, seed=seed,
            dtype=ctx.args.dtype, gradient_accumulation_steps=ctx.args.gradient_accumulation_steps,
            gradient_checkpointing=ctx.args.gradient_checkpointing,
            world_size=getattr(ctx.args, "target_world_size", 1),
            attn_implementation=getattr(ctx.args, "attn_implementation", None),
            length_bucketing=getattr(ctx.args, "length_bucketing", True),
        )
        with ctx.accountant.stage("target_train_eval", peft_id=peft.peft_id, task_id=tc.task_id) as cost_meta:
            res = train_and_eval(samples=samples, peft=peft, eval_set=tc.eval_set, cfg=cfg,
                                 model=model, tokenizer=tok, task_metric=task_metric)
            if "training_gpu_hours" in res.extra:
                cost_meta["gpu_phase_hours"] = {"training": res.extra["training_gpu_hours"],
                    "evaluation": res.extra["evaluation_gpu_hours"]}
                cost_meta["extra"] = {"gpu_phase_allocations": {
                    "training": cfg.world_size if cfg.device.startswith("cuda") else 0,
                    "evaluation": 1 if cfg.device.startswith("cuda") else 0}}
        row.metric_name, row.metric, row.eval_loss = res.metric_name, res.metric, res.eval_loss
        row.target_train_gpu_h = ctx.accountant.read_events()[-1].gpu_hours
        row.extra.update(res.extra)
        row.extra["target_output_dir"] = str(cfg.output_dir)
    write_result(ctx.results_path, row)
    log.info(f"[{ctx.experiment}] {row.method:<16} peft={peft_name:<14} task={task_name:<10} "
             f"b={budget} seed={seed} metric={row.metric:.4f} ndcg={row.ndcg_at_k:.3f}")
    return row


def run_cell(ctx: RunContext, *, method: str, peft_name: str, task_name: str,
             budget: float, seed: int, method_tag: str | None = None,
             extra: dict | None = None) -> ResultRow:
    """Select with `method` then evaluate. Thin wrapper over evaluate_selection."""
    tc = ctx.task(task_name)
    key = (method, peft_name, tc.task_id, budget, ctx.args.selection_seed)
    if key in ctx._selections:
        ids, _, dense = ctx._selections[key]
        select_sec, select_gpu_h = 0.0, 0.0
    else:
        ids, select_sec, dense = select(ctx, method, peft_name, tc, budget, seed)
        ctx._selections[key] = (ids, select_sec, dense)
        select_gpu_h = ctx.last_selection_gpu_h
    return evaluate_selection(
        ctx, peft_name=peft_name, task_name=task_name, budget=budget, seed=seed,
        ids=ids, method_tag=method_tag or method, dense=dense, select_sec=select_sec,
        extra={**(extra or {}), "selection_seed": ctx.args.selection_seed,
               "subset_sha256": stable_hash(ids, length=64)}, select_gpu_h=select_gpu_h,
    )
