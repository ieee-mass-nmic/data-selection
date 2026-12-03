"""Export the paper's top-20 semantic neighbors, or record their completed review."""
import argparse
import json
from pathlib import Path

from pcu_select.data.audit import export_semantic_audit, record_semantic_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--model-revision", help="Immutable model commit used by the semantic encoder.")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--chunk-size", type=int, default=1024,
                        help="Durable encoding chunk; SentenceTransformer sorts its texts by length.")
    parser.add_argument("--cache-dir", type=Path, help="Shared identity/content cache across pool revisions.")
    parser.add_argument("--review", type=Path,
                        help="Completed schema-2 review with a retained protocol, review_method, and "
                             "a decision/reason for every neighbor pair; otherwise export an unfilled template.")
    args = parser.parse_args()
    if args.review:
        report = record_semantic_review(args.data_dir, args.review)
    else:
        report = export_semantic_audit(args.data_dir, device=args.device, batch_size=args.batch_size,
                                      revision=args.model_revision, dtype=args.dtype,
                                      cache_dir=args.cache_dir, chunk_size=args.chunk_size)
    print(json.dumps(report, indent=2))
    if report["status"] == "contamination_found":
        raise SystemExit("Semantic overlap found; rebuild/backfill the pool before paper experiments.")


if __name__ == "__main__":
    main()
