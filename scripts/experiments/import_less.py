"""Import LESS output aligned by sample_id, with its measured cost/provenance.

Input parquet: sample_id, score. Metadata JSON: source_revision, command,
gpu_hours, wall_time_sec, device. Optional datastore/query cost components allow
shared datastore costs to be counted once when importing multiple tasks.
"""
import argparse
from pcu_select.pipeline.provenance import launch_scope
import hashlib
import json
from pathlib import Path
import shutil

from pcu_select.baselines.influence import load_influence, score_path
from pcu_select.data import JsonlPool, load_sketch
from pcu_select.experiments import resolve_peft


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--model", default="llama2-7b")
    p.add_argument("--peft", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--sketch-seed", type=int, default=0)
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        peft = resolve_peft(args.peft, args.model)
        sketch = load_sketch(args.workdir / "task/sketches" / f"{args.task}_{args.sketch_seed}.json")
        metadata = json.loads(args.metadata.read_text())
        required = {"source_revision", "command", "gpu_hours", "wall_time_sec", "device"}
        if not required <= metadata.keys():
            raise ValueError(f"missing LESS provenance/cost fields: {sorted(required - metadata.keys())}")
        dest = score_path(args.workdir, "less", peft.peft_id, sketch.task_id)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.scores, dest / "scores.parquet")
        metadata.update(method="less", peft_id=peft.peft_id, task_id=sketch.task_id,
                        scores_sha256=hashlib.sha256(args.scores.read_bytes()).hexdigest())
        (dest / "metadata.json").write_text(json.dumps(metadata, indent=2))
        load_influence(args.workdir, "less", peft.peft_id, sketch.task_id,
                       [s.sample_id for s in JsonlPool.from_jsonl(args.pool)])
        print(dest)


if __name__ == "__main__":
    main()
