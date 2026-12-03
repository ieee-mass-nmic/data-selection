"""Construct the paper pool, task sketches, and evaluation exports from a manifest."""
import argparse
from pathlib import Path

from pcu_select.data.paper_pool import prepare_paper_data
from pcu_select.pipeline.data import revalidate_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/pcu-select/datasets")
    parser.add_argument("--allow-protocol-overrides", action="store_true",
                        help="Allow smaller/custom fixtures; record departures from the paper in provenance.")
    parser.add_argument("--revalidate-existing", action="store_true",
                        help="Verify an existing snapshot under current strict criteria; retain preparation history.")
    args = parser.parse_args()
    if args.revalidate_existing:
        if args.allow_protocol_overrides:
            parser.error("--revalidate-existing always uses strict current criteria")
        report = revalidate_snapshot(args.output_dir, args.manifest)
        print(f"Revalidated {report['pool_rows']} candidates; semantic review: {report['semantic_review_status']}")
        return
    report = prepare_paper_data(args.manifest, args.output_dir, cache_dir=args.cache_dir,
                                strict_paper=not args.allow_protocol_overrides)
    print(f"Prepared {report['pool_rows']} candidates; provenance: {args.output_dir / 'provenance.json'}")


if __name__ == "__main__":
    main()
